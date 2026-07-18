//! Mid-turn keyboard watcher: while the agent is working, watch stdin for
//!   - ESC (or Ctrl+C) → cancel the turn cooperatively (context is kept)
//!   - printable input + Enter → queue the line into the conversation
//!     (it is injected into the transcript at the next model call).
//!
//! Implementation notes:
//!   - Uses raw termios via libc (no extra deps): noncanonical, no echo, no
//!     ISIG — but KEEPS OPOST/ONLCR so the renderer's "\n" output doesn't
//!     staircase. The original flags are restored on drop.
//!   - Input is echo'd manually (ECHO is off): typed chars appear as the user
//!     types; Enter commits the line to the injection queue with a dim note.
//!   - Only activates on a real TTY; piped stdin is left untouched.

use focket_rs::CancellationToken;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// A queued user line, shared with the flow (Decide drains it per round).
pub type InjectionQueue = Arc<Mutex<Vec<String>>>;

pub fn new_injection_queue() -> InjectionQueue {
    Arc::new(Mutex::new(Vec::new()))
}

/// Pop the oldest queued line (FIFO), if any.
pub fn take_injection(queue: &InjectionQueue) -> Option<String> {
    let mut q = queue.lock().unwrap();
    if q.is_empty() { None } else { Some(q.remove(0)) }
}

struct TermiosGuard {
    fd: i32,
    orig: libc::termios,
}

impl TermiosGuard {
    /// Switch stdin to noncanonical, no-echo, no-ISIG mode (VMIN=0, VTIME=1 so
    /// reads return within ~100ms and the watcher thread can notice its stop
    /// flag). Output processing is left alone.
    fn enter(fd: i32) -> Option<TermiosGuard> {
        unsafe {
            let mut orig: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(fd, &mut orig) != 0 {
                return None;
            }
            let mut raw = orig;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
            raw.c_cc[libc::VMIN] = 0;
            raw.c_cc[libc::VTIME] = 1;
            if libc::tcsetattr(fd, libc::TCSANOW, &raw) != 0 {
                return None;
            }
            Some(TermiosGuard { fd, orig })
        }
    }
}

impl Drop for TermiosGuard {
    fn drop(&mut self) {
        unsafe {
            libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
        }
    }
}

/// Watches stdin during one agent turn. Drop it to stop watching and restore
/// the terminal. Construct via [`KeyWatcher::start`].
pub struct KeyWatcher {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    _guard: TermiosGuard,
}

/// Shared pause flag: the REPL's line editor sets it while IT owns stdin
/// (rustyline prompts, the --ask confirm, the masked key read), so the watcher
/// never fights a sub-prompt for input.
pub type SuspendFlag = Arc<AtomicBool>;

pub fn new_suspend_flag() -> SuspendFlag {
    Arc::new(AtomicBool::new(false))
}

impl KeyWatcher {
    /// Start watching. `interrupt` yields the turn's cancellation token (taken
    /// + cancelled on ESC/Ctrl+C); `injections` receives committed lines.
    /// Returns None when stdin is not a TTY (nothing to watch).
    pub fn start(
        interrupt: Arc<Mutex<Option<CancellationToken>>>,
        injections: InjectionQueue,
        suspend: SuspendFlag,
    ) -> Option<KeyWatcher> {
        use std::io::IsTerminal;
        if !std::io::stdin().is_terminal() {
            return None;
        }
        let guard = TermiosGuard::enter(0)?;
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let stop = stop.clone();
            std::thread::spawn(move || watch_loop(stop, suspend, interrupt, injections))
        };
        Some(KeyWatcher {
            stop,
            thread: Some(thread),
            _guard: guard,
        })
    }
}

impl Drop for KeyWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        // TermiosGuard::drop restores the terminal after the thread exits.
    }
}

fn echo(s: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(s.as_bytes());
    let _ = out.flush();
}

fn cancel_turn(interrupt: &Arc<Mutex<Option<CancellationToken>>>) {
    if let Some(token) = interrupt.lock().unwrap().take() {
        echo("\x1b[2m  ⎋ esc — interrupting (context kept)\x1b[0m\r\n");
        token.cancel();
    }
}

fn watch_loop(
    stop: Arc<AtomicBool>,
    suspend: SuspendFlag,
    interrupt: Arc<Mutex<Option<CancellationToken>>>,
    injections: InjectionQueue,
) {
    let mut stdin = std::io::stdin().lock();
    let mut line = String::new();
    // UTF-8 continuation buffer for multibyte chars split across reads.
    let mut pending: Vec<u8> = vec![];
    let mut buf = [0u8; 256];
    while !stop.load(Ordering::Relaxed) {
        if suspend.load(Ordering::Relaxed) {
            // A sub-prompt (rustyline / --ask confirm / key read) owns stdin.
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        }
        let n = match stdin.read(&mut buf) {
            Ok(n) => n,
            Err(_) => break,
        };
        if n == 0 {
            continue; // VTIME tick — re-check the stop flag
        }
        let mut i = 0;
        while i < n {
            let b = buf[i];
            i += 1;
            // Inside an escape sequence (arrow keys etc.)? Skip its bytes.
            if b == 0x1b {
                if i < n && (buf[i] == b'[' || buf[i] == b'O') {
                    // CSI/SS3 sequence: consume until a final byte (0x40–0x7E).
                    i += 1;
                    while i < n {
                        let fb = buf[i];
                        i += 1;
                        if (0x40..=0x7e).contains(&fb) {
                            break;
                        }
                    }
                    continue;
                }
                // A bare ESC (no following bytes this read) = the Escape key.
                cancel_turn(&interrupt);
                continue;
            }
            if b == 0x03 {
                // Ctrl+C (ISIG is off, so it arrives as a byte).
                cancel_turn(&interrupt);
                continue;
            }
            if b == b'\r' || b == b'\n' {
                echo("\r\n");
                let committed = std::mem::take(&mut line);
                let committed = committed.trim().to_string();
                if !committed.is_empty() {
                    injections.lock().unwrap().push(committed.clone());
                    echo(&format!("\x1b[2m  ↪ queued: {committed}\x1b[0m\r\n"));
                }
                continue;
            }
            if b == 0x7f {
                // Backspace: erase the last char (visually + in the buffer).
                if line.pop().is_some() {
                    echo("\x08 \x08");
                }
                continue;
            }
            // Accumulate UTF-8; only echo/append complete scalar values.
            pending.push(b);
            match std::str::from_utf8(&pending) {
                Ok(s) => {
                    let s = s.to_string();
                    // Ignore other control chars (tab is fine to keep).
                    if s.chars().any(|c| !c.is_control() || c == '\t') {
                        line.push_str(&s);
                        echo(&s);
                    }
                    pending.clear();
                }
                Err(e) if e.error_len().is_some() => {
                    pending.clear(); // invalid byte — drop it
                }
                Err(_) => {} // incomplete sequence — wait for more bytes
            }
        }
    }
}
