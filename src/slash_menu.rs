//! Interactive slash-command menu (Claude Code style).
//!
//! When the first keystroke at the REPL prompt is `/`, a dropdown of matching
//! commands appears under the input and filters live as the user types:
//!
//!   - bare `/` lists everything, MRU-first (via `menu_history`), then
//!     alphabetical — no section headers, just ordering
//!   - matching is case-insensitive, tiered: exact token > token prefix >
//!     token substring > description substring
//!   - Up/Down (or Ctrl+P/N) move the selection, wrapping around
//!   - Tab inserts the command with a trailing space (for args) and closes
//!     the menu; Space closes the menu and continues editing (text kept,
//!     handed to rustyline); Enter submits the highlighted command
//!   - Esc, or backspacing past the leading `/`, clears back to a blank
//!     *armed* prompt rather than handing off — typing `/` again immediately
//!     reopens the dropdown, as many times as the user backspaces and retries
//!   - zero matches → the menu disappears (Enter then submits the raw token,
//!     and the REPL reports an unknown command as usual)
//!   - at most six rows are shown, with a sliding window following the
//!     selection; a dim hint row explains the keys
//!
//! Anything that isn't a leading `/` (plain text, pastes, arrow keys) goes
//! straight to rustyline untouched: only that first byte is inspected, and a
//! non-`/` byte is handed over via `readline_with_initial` so the rest of the
//! input stream (including pasted newlines) flows through rustyline exactly
//! as before — at that point the menu can no longer reopen mid-line (rustyline
//! owns every keystroke until Enter). Non-TTY stdin bypasses the menu
//! entirely (plain readline).

/// One menu entry: the full token (`/models`, `/skill:brutal-review`) plus a
/// one-line description.
#[derive(Clone, Debug)]
pub struct SlashItem {
    pub token: String,
    pub desc: String,
}

/// Built-in slash commands + descriptions. This is the single description
/// table — the REPL menu, Tab completion and the legacy numbered menu all
/// read from it.
pub fn builtin_items() -> Vec<SlashItem> {
    const TABLE: &[(&str, &str)] = &[
        ("clear", "clear the transcript"),
        ("exit", "alias for /quit"),
        ("help", "show commands"),
        ("model", "alias for /models"),
        ("models", "pick a provider + model"),
        ("quit", "exit"),
        ("save", "save the session [name]"),
        ("sessions", "list + switch to a past session"),
        ("skill", "load a skill: /skill <name> [args]"),
        ("skills", "list discovered skills"),
        ("status", "show active model + config"),
        ("statusline", "set/show the status line"),
        ("tasks", "list persistent tasks"),
        ("tools", "list enabled tools"),
    ];
    TABLE
        .iter()
        .map(|(n, d)| SlashItem {
            token: format!("/{n}"),
            desc: d.to_string(),
        })
        .collect()
}

/// Rank `items` against `query` (the text after the `/`). Returns indices into
/// `items`, best first. An empty query lists everything: recents first (in
/// `recents` order — the menu-history keys, without the leading `/`), then the
/// caller's (alphabetical) order. Ties inside a tier keep the caller's order.
pub fn rank_items(items: &[SlashItem], query: &str, recents: &[String]) -> Vec<usize> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        let mut recents_idx: Vec<usize> = vec![];
        for r in recents {
            let key = format!("/{r}");
            if let Some(i) = items.iter().position(|it| it.token == key) {
                if !recents_idx.contains(&i) {
                    recents_idx.push(i);
                }
            }
        }
        let mut out = recents_idx.clone();
        out.extend((0..items.len()).filter(|i| !recents_idx.contains(i)));
        return out;
    }
    let mut scored: Vec<(u8, usize)> = vec![];
    for (i, it) in items.iter().enumerate() {
        let name = it.token.trim_start_matches('/').to_lowercase();
        let tier = if name == q {
            0
        } else if name.starts_with(&q) {
            1
        } else if name.contains(&q) {
            2
        } else if it.desc.to_lowercase().contains(&q) {
            3
        } else {
            continue;
        };
        scored.push((tier, i));
    }
    scored.sort_by_key(|&(t, i)| (t, i));
    scored.into_iter().map(|(_, i)| i).collect()
}

/// First index of the visible window: keeps the selection centered, clamped
/// to `[0, len - vis]`. Pure (unit-tested).
pub fn window_start(sel: usize, len: usize, vis: usize) -> usize {
    if len <= vis || vis == 0 {
        return 0;
    }
    sel.saturating_sub(vis / 2).min(len - vis)
}

/// Visible width of a string, ignoring ANSI CSI escape sequences.
pub fn visible_width(s: &str) -> usize {
    let mut w = 0;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            // Skip CSI: ESC [ params… final-byte.
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            w += 1;
        }
    }
    w
}

/// Truncate to a visible width, preserving (and not counting) ANSI escapes.
/// Appends a reset if any escape sequence was seen.
pub fn truncate_visible(s: &str, max: usize) -> String {
    let mut out = String::new();
    let mut w = 0;
    let mut escaped = false;
    let mut chars = s.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c == '\x1b' {
            escaped = true;
            out.push(chars.next().unwrap());
            for c in chars.by_ref() {
                out.push(c);
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
            continue;
        }
        if w >= max {
            break;
        }
        w += 1;
        out.push(chars.next().unwrap());
    }
    if escaped {
        out.push_str("\x1b[0m");
    }
    out
}

/* ------------------------------ raw input ------------------------------- */

/// All menu input is read with raw libc::read on fd 0 — NOT through
/// std::io::stdin().lock(), whose internal BufReader can read bytes ahead
/// into user space, where poll(2) on the fd can no longer see them (that
/// would break drain_escape's bare-Esc-vs-arrow disambiguation and swallow
/// bytes on handoff to rustyline).
///
/// Blocking read of one byte; None on EOF or error (like readline's EOF).
fn read_byte() -> Option<u8> {
    let mut b = [0u8; 1];
    let n = unsafe { libc::read(0, b.as_mut_ptr() as *mut libc::c_void, 1) };
    if n == 1 { Some(b[0]) } else { None }
}

/// True when stdin has data waiting within `ms` milliseconds.
fn poll_stdin(ms: i32) -> bool {
    unsafe {
        let mut pfd = libc::pollfd {
            fd: 0,
            events: libc::POLLIN,
            revents: 0,
        };
        libc::poll(&mut pfd, 1, ms) > 0
    }
}

/// After a 0x1b: collect the rest of an escape sequence. A bare Esc keypress
/// yields an empty vec (nothing arrives within the timeout). Only CSI (`[`)
/// and SS3 (`O`) sequences consume through a final byte — an Alt+key chord
/// (Esc followed by a plain char) stops after that char so fast typing after
/// Esc is never mistaken for a sequence.
fn drain_escape() -> Vec<u8> {
    if !poll_stdin(40) {
        return vec![];
    }
    let mut seq = vec![];
    if let Some(b) = read_byte() {
        seq.push(b);
    }
    if matches!(seq.first(), Some(b'[' | b'O')) {
        // CSI/SS3: consume until the final byte (0x40..=0x7E).
        while poll_stdin(40) {
            let Some(b) = read_byte() else { break };
            seq.push(b);
            if (0x40..=0x7e).contains(&b) {
                break;
            }
            if seq.len() > 8 {
                break; // sanity cap
            }
        }
    }
    seq
}

/* ------------------------------ rendering ------------------------------- */

const MAX_VISIBLE: usize = 6;

fn term_cols() -> usize {
    terminal_size::terminal_size()
        .map(|(w, _)| w.0 as usize)
        .unwrap_or(80)
}

/// Write a pre-built escape/text blob to stdout, flushed. The menu owns the
/// terminal while it runs (the key watcher is suspended), so a direct write is
/// safe and never races the renderer.
fn emit(s: &str) {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(s.as_bytes());
    let _ = out.flush();
}

/// The dim key-hint row shown under the dropdown.
fn hint_row(color: bool) -> &'static str {
    if color {
        "\x1b[2m  ↑/↓ navigate · tab insert · enter run · esc close\x1b[0m"
    } else {
        "  up/down navigate · tab insert · enter run · esc close"
    }
}

/// One rendered menu row (a match line): styled, ANSI-aware truncated to
/// `cols`. `abs == sel` marks the highlighted entry.
fn match_row(item: &SlashItem, abs: usize, sel: usize, name_w: usize, cols: usize, color: bool) -> String {
    let name = format!("{:width$}", item.token, width = name_w);
    let desc: String = item.desc.chars().take(80).collect();
    let row_text = if color {
        if abs == sel {
            format!(" {name} {desc} ")
        } else {
            format!(" \x1b[36m{name}\x1b[0m \x1b[2m{desc}\x1b[0m")
        }
    } else {
        let marker = if abs == sel { ">" } else { " " };
        format!("{marker} {name} {desc}")
    };
    let body = truncate_visible(&row_text, cols.saturating_sub(1));
    if color && abs == sel {
        format!("\x1b[7m{body}\x1b[0m")
    } else {
        body
    }
}

fn render(
    prompt: &str,
    line: &str,
    items: &[SlashItem],
    matches: &[usize],
    sel: usize,
    name_w: usize,
    color: bool,
) {
    // Pinned layout active: draw into the reserved footer with ABSOLUTE
    // cursor positioning (no newlines) so the dropdown never scrolls the
    // DECSTBM region or the pinned status/prompt rows.
    if let Some((input_row, reserve)) = crate::layout::menu_region() {
        render_pinned(input_row, reserve, prompt, line, items, matches, sel, name_w, color);
    } else {
        render_relative(prompt, line, items, matches, sel, name_w, color);
    }
}

/// Absolute-positioned render into the pinned footer (see [`render`]).
#[allow(clippy::too_many_arguments)]
fn render_pinned(
    input_row: usize,
    reserve: usize,
    prompt: &str,
    line: &str,
    items: &[SlashItem],
    matches: &[usize],
    sel: usize,
    name_w: usize,
    color: bool,
) {
    let cols = term_cols();
    // Input row: prompt + current text.
    let mut s = format!("\x1b[{input_row};1H\x1b[2K{prompt}{line}");
    let mut drawn = 0usize;
    if !matches.is_empty() {
        let vis = matches.len().min(MAX_VISIBLE);
        let start = window_start(sel, matches.len(), vis);
        for (row, &idx) in matches[start..start + vis].iter().enumerate() {
            let mrow = input_row + 1 + drawn;
            s.push_str(&format!("\x1b[{mrow};1H\x1b[2K"));
            s.push_str(&match_row(&items[idx], start + row, sel, name_w, cols, color));
            drawn += 1;
        }
        let mrow = input_row + 1 + drawn;
        s.push_str(&format!("\x1b[{mrow};1H\x1b[2K"));
        s.push_str(&truncate_visible(hint_row(color), cols.saturating_sub(1)));
        drawn += 1;
    }
    // Blank any reserved rows the (possibly shorter) menu didn't fill.
    for r in (input_row + 1 + drawn)..=(input_row + reserve) {
        s.push_str(&format!("\x1b[{r};1H\x1b[2K"));
    }
    // Park the cursor on the input row, just after the prompt + text.
    let col = visible_width(prompt) + line.chars().count() + 1;
    s.push_str(&format!("\x1b[{input_row};{col}H"));
    emit(&s);
}

/// Relative, bottom-anchored render for the layout-inactive fallback (a TTY
/// too short for the pinned layout). Draws the menu below the prompt with
/// newlines and returns the cursor to the prompt row.
fn render_relative(
    prompt: &str,
    line: &str,
    items: &[SlashItem],
    matches: &[usize],
    sel: usize,
    name_w: usize,
    color: bool,
) {
    let cols = term_cols();
    // Carriage return + clear-to-end-of-screen: redraw the prompt row and
    // everything below it (the menu rows) from scratch.
    let mut s = String::from("\r\x1b[0J");
    s.push_str(prompt);
    s.push_str(line);
    let mut rows = 0;
    if !matches.is_empty() {
        let vis = matches.len().min(MAX_VISIBLE);
        let start = window_start(sel, matches.len(), vis);
        for (row, &idx) in matches[start..start + vis].iter().enumerate() {
            rows += 1;
            s.push('\n');
            s.push_str(&match_row(&items[idx], start + row, sel, name_w, cols, color));
        }
        rows += 1;
        s.push('\n');
        s.push_str(&truncate_visible(hint_row(color), cols.saturating_sub(1)));
        // Return the cursor to the prompt row, after prompt + line.
        s.push_str(&format!("\x1b[{rows}A\r"));
        let fw = visible_width(prompt) + line.chars().count();
        if fw > 0 {
            s.push_str(&format!("\x1b[{fw}C"));
        }
    }
    emit(&s);
}

/// Clear the dropdown, leaving a clean bare prompt. Pinned: erase the reserved
/// footer rows and redraw `prompt` on the input row. Fallback: clear to end of
/// screen from the prompt row.
fn clear_menu(prompt: &str) {
    if let Some((input_row, reserve)) = crate::layout::menu_region() {
        let mut s = format!("\x1b[{input_row};1H\x1b[2K{prompt}");
        for r in (input_row + 1)..=(input_row + reserve) {
            s.push_str(&format!("\x1b[{r};1H\x1b[2K"));
        }
        let col = visible_width(prompt) + 1;
        s.push_str(&format!("\x1b[{input_row};{col}H"));
        emit(&s);
    } else {
        emit("\r\x1b[0J");
    }
}

/// Clear the dropdown and echo the final submitted line (like readline's
/// Enter). Pinned: leave `prompt + text` on the input row, erase the reserved
/// footer rows (turn output then flows into the scroll region above). Fallback:
/// clear to end of screen and print the line with a newline.
fn echo_submission(prompt: &str, text: &str) {
    if let Some((input_row, reserve)) = crate::layout::menu_region() {
        let mut s = format!("\x1b[{input_row};1H\x1b[2K{prompt}{text}");
        for r in (input_row + 1)..=(input_row + reserve) {
            s.push_str(&format!("\x1b[{r};1H\x1b[2K"));
        }
        emit(&s);
    } else {
        emit(&format!("\r\x1b[0J{prompt}{text}\r\n"));
    }
}

/* ------------------------------ the loop -------------------------------- */

/// The result of one `read_fn` (rustyline) read, as seen by [`read_line`].
pub enum LineRead {
    /// A plain accepted line — return it as the user's input.
    Line(String),
    /// `/` was pressed at a word boundary (see `cli::OpenMenuOnSlash`): open
    /// the dropdown, splicing the chosen command between `prefix` and `suffix`
    /// (the text before/after the cursor). Both empty ⇒ the whole line is the
    /// command.
    OpenMenu { prefix: String, suffix: String },
}

/// Read one REPL input line, with the live `/` dropdown layered on top of
/// rustyline. `read_fn(prompt, initial)` runs one rustyline read (with
/// `initial` pre-inserted) and reports either a plain [`LineRead::Line`] or a
/// [`LineRead::OpenMenu`] request. Because the request is a function of
/// buffer/cursor state — not keystroke order — the dropdown opens whether `/`
/// is the first keystroke, typed after clearing text, or typed mid-line
/// (`abc /command xyz`); it mirrors how the reference (Ink) UI derives its
/// command menu purely from the input value.
///
/// When the dropdown re-arms (Esc / backspaced the `/` away), we loop back
/// into rustyline seeded with the surrounding text, so `/` keeps reopening it.
/// Returns None on EOF / Ctrl+C / Ctrl+D.
pub fn read_line(
    prompt: &str,
    items: &[SlashItem],
    recents: &[String],
    mut read_fn: impl FnMut(&str, &str) -> Option<LineRead>,
) -> Option<String> {
    let mut initial = String::new();
    loop {
        match read_fn(prompt, &initial)? {
            LineRead::Line(line) => return Some(line),
            LineRead::OpenMenu { prefix, suffix } => {
                match run_dropdown(prompt, items, recents, &prefix, &suffix) {
                    // Whole-line command (no surrounding text): run it now.
                    DropdownOutcome::Submit(full) if prefix.is_empty() && suffix.is_empty() => {
                        echo_submission(prompt, &full);
                        return Some(full);
                    }
                    // Command spliced into surrounding text: hand back to
                    // rustyline so the user can keep editing before submitting.
                    DropdownOutcome::Submit(full) => {
                        clear_menu(prompt);
                        initial = full;
                    }
                    DropdownOutcome::ReArm => {
                        clear_menu(prompt);
                        initial = format!("{prefix}{suffix}");
                    }
                    DropdownOutcome::HandOff(text) => {
                        clear_menu(prompt);
                        initial = text;
                    }
                    DropdownOutcome::Cancel => {
                        clear_menu(prompt);
                        return None;
                    }
                }
            }
        }
    }
}

/// Outcome of one interactive dropdown session. Each carries the full line
/// with the chosen command already spliced between the trigger's prefix/suffix.
enum DropdownOutcome {
    /// Enter: run the highlighted (or raw) command.
    Submit(String),
    /// Esc, or backspaced past the leading `/`: re-read a fresh rustyline line
    /// (typing `/` reopens the dropdown).
    ReArm,
    /// Tab or Space: keep the text, hand back to rustyline for free-form
    /// editing (args, or anything the live menu doesn't need to see).
    HandOff(String),
    /// EOF / Ctrl+C / Ctrl+D.
    Cancel,
}

/// The interactive dropdown, seeded with `/` after rustyline signalled the
/// menu. `prefix`/`suffix` are the text before/after the cursor at the trigger
/// — the chosen command is spliced between them, and the input row renders as
/// `prompt + prefix + <typed>`. Owns raw stdin for its lifetime (rustyline
/// restored cooked mode when it returned). Renders and filters live until a
/// decisive outcome (see [`DropdownOutcome`]).
fn run_dropdown(
    prompt: &str,
    items: &[SlashItem],
    recents: &[String],
    prefix: &str,
    suffix: &str,
) -> DropdownOutcome {
    let Some(_guard) = crate::keys::TermiosGuard::enter_raw(0) else {
        // No raw mode: fall straight back to a plain rustyline read.
        return DropdownOutcome::ReArm;
    };
    // Fold the prefix into the rendered prompt so the input row shows the
    // surrounding text; cursor-column math (visible_width) then lands correctly.
    let render_prompt = format!("{prompt}{prefix}");
    // Splice a chosen/typed slash-token back into the full line.
    let splice = |mid: &str| format!("{prefix}{mid}{suffix}");
    let name_w = items
        .iter()
        .map(|i| i.token.chars().count())
        .max()
        .unwrap_or(0)
        + 2;
    let color = !crate::render::no_color();
    let mut line = String::from("/");
    let mut sel = 0usize;
    let mut matches = rank_items(items, "", recents);
    render(&render_prompt, &line, items, &matches, sel, name_w, color);

    let mut pending: Vec<u8> = vec![]; // UTF-8 continuation buffer
    loop {
        let Some(b) = read_byte() else {
            return DropdownOutcome::Cancel; // EOF mid-menu
        };
        match b {
            0x1b => {
                let seq = drain_escape();
                match seq.as_slice() {
                    [b'[', b'A'] | [b'O', b'A'] => {
                        if !matches.is_empty() {
                            sel = if sel == 0 { matches.len() - 1 } else { sel - 1 };
                        }
                    }
                    [b'[', b'B'] | [b'O', b'B'] => {
                        if !matches.is_empty() {
                            sel = (sel + 1) % matches.len();
                        }
                    }
                    [] => return DropdownOutcome::ReArm, // bare Esc
                    _ => {}
                }
            }
            0x03 | 0x04 => return DropdownOutcome::Cancel, // ^C / ^D
            0x0e => {
                // Ctrl+N — next
                if !matches.is_empty() {
                    sel = (sel + 1) % matches.len();
                }
            }
            0x10 => {
                // Ctrl+P — previous
                if !matches.is_empty() {
                    sel = if sel == 0 { matches.len() - 1 } else { sel - 1 };
                }
            }
            b'\r' | b'\n' => {
                // Submit the highlighted command; with no matches, submit
                // the raw token (the REPL reports it unknown, as usual).
                let chosen = matches
                    .get(sel)
                    .map(|&i| items[i].token.clone())
                    .unwrap_or_else(|| line.clone());
                return DropdownOutcome::Submit(splice(&chosen));
            }
            0x09 => {
                // Tab: insert the command + trailing space (args mode).
                if let Some(&i) = matches.get(sel) {
                    return DropdownOutcome::HandOff(splice(&format!("{} ", items[i].token)));
                }
            }
            b' ' => {
                // Space closes the menu: keep typing (args or free text).
                return DropdownOutcome::HandOff(splice(&format!("{line} ")));
            }
            0x7f => {
                line.pop();
                if line.is_empty() {
                    // Backspaced past the '/': re-arm a blank prompt.
                    return DropdownOutcome::ReArm;
                }
                sel = 0;
                matches = rank_items(items, &line[1..], recents);
            }
            _ => {
                pending.push(b);
                match std::str::from_utf8(&pending) {
                    Ok(s) => {
                        let s = s.to_string();
                        if s.chars().all(|c| !c.is_control()) {
                            line.push_str(&s);
                            sel = 0;
                            matches = rank_items(items, &line[1..], recents);
                        }
                        pending.clear();
                    }
                    Err(e) if e.error_len().is_some() => pending.clear(),
                    Err(_) => {} // incomplete — wait for more bytes
                }
            }
        }
        render(&render_prompt, &line, items, &matches, sel, name_w, color);
    }
}
