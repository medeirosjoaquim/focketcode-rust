//! Pinned bottom layout for interactive turns.
//!
//! During an agent turn the terminal is split in two:
//!
//! ```text
//!   rows 1..H-2   scroll region — responses, tool calls, spinner stream here
//!   row  H-1      status line (pinned)
//!   row  H        prompt/input row (pinned) — mid-turn typing echoes here
//! ```
//!
//! Scrolling is confined to the region with DECSTBM (`\x1b[top;bot r`), so
//! streaming output never pushes the status/prompt area off-screen. The
//! `KeyWatcher`'s typed-char echo is routed to the input row with
//! save/restore cursor sequences, so it never disturbs the output cursor.
//!
//! Every write goes through one global mutex: the renderer/bash stream (main
//! task) and the key watcher (its own thread) can never interleave mid-escape
//! sequence. Between turns the layout is disabled and the REPL prints
//! linearly at the true bottom as before.
//!
//! Disabled automatically when stdout is not a TTY or the terminal is too
//! short (< 8 rows) — behavior then matches the plain linear layout.

use std::io::Write;
use std::sync::Mutex;

/// Prompt marker drawn at the input row (`❯ ` = 2 display columns).
const PROMPT: &str = "\x1b[36m❯\x1b[0m ";
const PROMPT_WIDTH: usize = 2;
/// Minimum terminal height for the pinned layout.
const MIN_ROWS: usize = 8;

/// The pure layout state machine: emits escape sequences, tracks the input
/// echo column. Unit-testable without a TTY.
pub struct Layout {
    /// Terminal rows (H).
    rows: usize,
    /// Pinned status lines above the input row (0 or 1).
    status_rows: usize,
    /// 1-based column where the next typed char lands on the input row.
    input_col: usize,
}

impl Layout {
    pub fn new(rows: usize, status_rows: usize) -> Self {
        Layout {
            rows,
            status_rows,
            input_col: PROMPT_WIDTH + 1,
        }
    }

    /// Last row of the output scroll region.
    fn region_bottom(&self) -> usize {
        self.rows - self.status_rows - 1
    }

    /// Sequences to enter the pinned layout: draw the status line + bare
    /// prompt at the true bottom, confine scrolling above them, and land the
    /// output cursor at the region bottom. `status` is the already-styled
    /// status line (first line only is pinned). `clear_up` rows above the
    /// cursor are erased first (the pre-turn status + prompt echo they
    /// replace — they are re-drawn here at the bottom).
    pub fn enter_seq(&self, status: Option<&str>, clear_up: usize) -> String {
        let mut s = String::new();
        if clear_up > 0 {
            s.push_str(&format!("\x1b[{clear_up}A"));
            for _ in 0..clear_up {
                s.push_str("\x1b[2K\x1b[1B");
            }
        }
        if self.status_rows == 1 {
            let text = status.unwrap_or_default();
            s.push_str(&format!("\x1b[{};1H\x1b[2K\x1b[2m{text}\x1b[0m", self.rows - 1));
        }
        s.push_str(&format!("\x1b[{};1H\x1b[2K{PROMPT}", self.rows));
        let rb = self.region_bottom();
        s.push_str(&format!("\x1b[1;{rb}r\x1b[{rb};1H\x1b[2K"));
        s
    }

    /// Sequences to leave the pinned layout: drop the scroll region, retire
    /// the transient pinned rows (status, prompt), and land at a fresh true
    /// bottom line where the REPL continues linearly.
    pub fn exit_seq(&self) -> String {
        let mut s = String::from("\x1b[r");
        for r in (self.rows - self.status_rows)..=self.rows {
            s.push_str(&format!("\x1b[{r};1H\x1b[2K"));
        }
        s.push_str(&format!("\x1b[{};1H\n", self.rows));
        s
    }

    /// Echo typed input onto the pinned input row without disturbing the
    /// output cursor (save/jump/print/restore). Tracks the echo column.
    pub fn echo_seq(&mut self, text: &str) -> String {
        let seq = format!(
            "\x1b7\x1b[{};{}H{text}\x1b8",
            self.rows, self.input_col
        );
        self.input_col += text.chars().count();
        seq
    }

    /// Erase one char on the input row (backspace). None when the input row
    /// is already at the prompt home.
    pub fn backspace_seq(&mut self) -> Option<String> {
        if self.input_col <= PROMPT_WIDTH + 1 {
            return None;
        }
        self.input_col -= 1;
        Some(format!("\x1b7\x1b[{};{}H \x1b8", self.rows, self.input_col))
    }

    /// Clear the input row (a committed line leaves it) and re-draw the bare
    /// prompt for the next one.
    pub fn commit_seq(&mut self) -> String {
        self.input_col = PROMPT_WIDTH + 1;
        format!("\x1b7\x1b[{};1H\x1b[2K{PROMPT}\x1b8", self.rows)
    }
}

/* --------------------------- global runtime ----------------------------- */

static LAYOUT: Mutex<Option<Layout>> = Mutex::new(None);

fn write(s: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(s.as_bytes());
    let _ = out.flush();
}

fn tty_rows() -> Option<usize> {
    use std::io::IsTerminal;
    if !std::io::stdout().is_terminal() {
        return None;
    }
    terminal_size::terminal_size().map(|(_, h)| h.0 as usize)
}

/// Enter the pinned layout for one turn. `status` = the REPL's status line
/// (first line pinned); `clear_up` = rows above the cursor to erase (the
/// pre-turn status + prompt echo). Returns true when the layout engaged.
pub fn enter(status: Option<&str>, clear_up: usize) -> bool {
    let Some(rows) = tty_rows() else { return false };
    if rows < MIN_ROWS {
        return false;
    }
    let status_rows = usize::from(status.is_some_and(|s| !s.is_empty()));
    let layout = Layout::new(rows, status_rows);
    let seq = layout.enter_seq(status, clear_up);
    *LAYOUT.lock().unwrap() = Some(layout);
    write(&seq);
    true
}

/// Leave the pinned layout (idempotent).
pub fn exit() {
    let layout = LAYOUT.lock().unwrap().take();
    if let Some(layout) = layout {
        write(&layout.exit_seq());
    }
}

pub fn is_enabled() -> bool {
    LAYOUT.lock().unwrap().is_some()
}

/// Output-area write (renderer, bash live stream). Always serialized against
/// watcher echoes; when the layout is active the cursor is guaranteed to be
/// back at the output position (echoes save/restore).
pub fn output(s: &str) {
    let _guard = LAYOUT.lock().unwrap();
    write(s);
}

/// A transcript note from the watcher thread (queued-line confirm, interrupt
/// notice): finishes the current output line, prints, re-lines.
pub fn note(text: &str) {
    output(&format!("\r\n{text}\r\n"));
}

/// Typed-char echo. Pinned: onto the input row. Fallback: plain inline echo.
pub fn echo_input(s: &str) {
    let mut guard = LAYOUT.lock().unwrap();
    match guard.as_mut() {
        Some(layout) => write(&layout.echo_seq(s)),
        None => write(s),
    }
}

/// Backspace in the input row (or fallback inline erase).
pub fn backspace() {
    let mut guard = LAYOUT.lock().unwrap();
    match guard.as_mut() {
        Some(layout) => {
            if let Some(seq) = layout.backspace_seq() {
                write(&seq);
            }
        }
        None => write("\x08 \x08"),
    }
}

/// Enter key in the input row: clear it (pinned) or move to a fresh line
/// (fallback).
pub fn commit_input() {
    let mut guard = LAYOUT.lock().unwrap();
    match guard.as_mut() {
        Some(layout) => write(&layout.commit_seq()),
        None => write("\r\n"),
    }
}
