//! Pinned bottom layout for the interactive REPL.
//!
//! The whole session (not just an agent turn) is split in two:
//!
//! ```text
//!   rows 1..H-9   scroll region — responses, tool calls, spinner stream here
//!   row  H-8      status line (pinned)
//!   row  H-7      prompt/input row (pinned) — typing echoes here, always
//!   rows H-6..H   reserved for the live `/` dropdown (blank when not shown)
//! ```
//!
//! Scrolling is confined to the region with DECSTBM (`\x1b[top;bot r`), so
//! streaming output never pushes the status/prompt area off-screen. The
//! `KeyWatcher`'s typed-char echo (mid-turn) and the slash-command dropdown
//! (idle, between turns) both draw within the reserved footer, using
//! save/restore cursor sequences so neither disturbs the output cursor.
//!
//! Every write goes through one global mutex: the renderer/bash stream (main
//! task) and the key watcher (its own thread) can never interleave mid-escape
//! sequence. The layout is entered once at session start and stays pinned
//! until the REPL exits — `enter()` is idempotent (safe to call every round,
//! e.g. to refresh the status text) and `goto_input`/`goto_output` reposition
//! the cursor between the footer and the scroll region as control passes
//! between rustyline (which owns the input row while reading a line) and
//! everything else (which writes into the scroll region).
//!
//! Disabled automatically when stdout is not a TTY or the terminal is too
//! short (< `MIN_ROWS`) — behavior then matches the plain linear layout.

use std::io::Write;
use std::sync::Mutex;

/// Prompt marker drawn at the input row (`❯ ` = 2 display columns).
const PROMPT: &str = "\x1b[36m❯\x1b[0m ";
const PROMPT_WIDTH: usize = 2;
/// Rows reserved below the input row for the live `/` dropdown (see
/// `slash_menu::MAX_VISIBLE` + its hint row) — kept blank otherwise.
const MENU_RESERVE: usize = 7;
/// Minimum terminal height for the pinned layout (footer + a usable scroll
/// area above it).
const MIN_ROWS: usize = 14;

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

    /// The fixed row the prompt (and rustyline / the slash dropdown) lives
    /// on — always `MENU_RESERVE` rows above the physical bottom, so the
    /// dropdown always has room to draw below it.
    fn input_row(&self) -> usize {
        self.rows - MENU_RESERVE
    }

    /// Last row of the output scroll region.
    fn region_bottom(&self) -> usize {
        self.input_row() - self.status_rows - 1
    }

    /// Sequences to enter (or refresh) the pinned layout: draw the status
    /// line + bare prompt, confine scrolling above them, and land the output
    /// cursor at the region bottom. `status` is the already-styled status
    /// line (first line only is pinned). `clear_up` rows above the cursor
    /// are erased first (stray inline output printed before pinning engaged).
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
            let row = self.input_row() - 1;
            s.push_str(&format!("\x1b[{row};1H\x1b[2K\x1b[2m{text}\x1b[0m"));
        }
        let ir = self.input_row();
        s.push_str(&format!("\x1b[{ir};1H\x1b[2K{PROMPT}"));
        // Blank the reserved dropdown zone below the prompt (leftover from a
        // previous round's menu, or a shorter one this round).
        for r in (ir + 1)..=self.rows {
            s.push_str(&format!("\x1b[{r};1H\x1b[2K"));
        }
        let rb = self.region_bottom();
        s.push_str(&format!("\x1b[1;{rb}r\x1b[{rb};1H\x1b[2K"));
        s
    }

    /// Sequences to leave the pinned layout: drop the scroll region, retire
    /// the transient pinned rows (status, prompt, dropdown reserve), and land
    /// at a fresh true bottom line where the REPL continues linearly.
    pub fn exit_seq(&self) -> String {
        let mut s = String::from("\x1b[r");
        for r in (self.input_row() - self.status_rows)..=self.rows {
            s.push_str(&format!("\x1b[{r};1H\x1b[2K"));
        }
        s.push_str(&format!("\x1b[{};1H\n", self.rows));
        s
    }

    /// Move the cursor to the pinned input row (column 1) — call before
    /// handing control to rustyline / the slash dropdown, which draw there
    /// (and, for the dropdown, into the reserved rows below it).
    pub fn goto_input_seq(&self) -> String {
        format!("\x1b[{};1H", self.input_row())
    }

    /// Move the cursor back to the output scroll region — call once control
    /// returns from rustyline / the dropdown, before any further output.
    pub fn goto_output_seq(&self) -> String {
        format!("\x1b[{};1H", self.region_bottom())
    }

    /// Echo typed input onto the pinned input row without disturbing the
    /// output cursor (save/jump/print/restore). Tracks the echo column.
    pub fn echo_seq(&mut self, text: &str) -> String {
        let seq = format!(
            "\x1b7\x1b[{};{}H{text}\x1b8",
            self.input_row(),
            self.input_col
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
        Some(format!(
            "\x1b7\x1b[{};{}H \x1b8",
            self.input_row(),
            self.input_col
        ))
    }

    /// Clear the input row (a committed line leaves it) and re-draw the bare
    /// prompt for the next one.
    pub fn commit_seq(&mut self) -> String {
        self.input_col = PROMPT_WIDTH + 1;
        format!(
            "\x1b7\x1b[{};1H\x1b[2K{PROMPT}\x1b8",
            self.input_row()
        )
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

/// Enter (or refresh) the pinned layout. `status` = the REPL's status line
/// (first line pinned); `clear_up` = rows above the cursor to erase (stray
/// inline output printed before the layout engaged — normally 0, since once
/// pinned every write already goes through `output`/`goto_input`). Idempotent:
/// safe to call every round to refresh the status text. Returns true when the
/// layout is engaged (false ⇒ too small / not a TTY, plain linear fallback).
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

/// Output-area write (renderer, bash live stream, REPL command output).
/// Always serialized against watcher echoes; when the layout is active the
/// caller must have the cursor at the output position (see `goto_output`).
pub fn output(s: &str) {
    let _guard = LAYOUT.lock().unwrap();
    write(s);
}

/// A transcript note from the watcher thread (queued-line confirm, interrupt
/// notice): finishes the current output line, prints, re-lines.
pub fn note(text: &str) {
    output(&format!("\r\n{text}\r\n"));
}

/// The pinned footer geometry for the live `/` dropdown, when the layout is
/// active: `(input_row, reserve)` — the 1-based row the prompt sits on and
/// the number of rows reserved directly below it. The dropdown draws into
/// those rows with absolute positioning (no newlines) so it never scrolls the
/// pinned region. None ⇒ layout inactive; the dropdown falls back to its own
/// relative, bottom-anchored rendering.
pub fn menu_region() -> Option<(usize, usize)> {
    let guard = LAYOUT.lock().unwrap();
    guard.as_ref().map(|l| (l.input_row(), MENU_RESERVE))
}

/// Move the cursor to the pinned input row before rustyline / the slash
/// dropdown reads a line (no-op when the layout is inactive: they then draw
/// at the plain, linear cursor position as usual).
pub fn goto_input() {
    let guard = LAYOUT.lock().unwrap();
    if let Some(layout) = guard.as_ref() {
        write(&layout.goto_input_seq());
    }
}

/// Move the cursor back to the output region once a line has been read (see
/// `goto_input`); no-op when the layout is inactive.
pub fn goto_output() {
    let guard = LAYOUT.lock().unwrap();
    if let Some(layout) = guard.as_ref() {
        write(&layout.goto_output_seq());
    }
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
