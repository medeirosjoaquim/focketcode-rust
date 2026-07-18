//! Terminal renderer. A pure consumer of [`FlowEvent`]: it turns structured
//! flow events into coloured terminal output. Keeping it separate from the flow
//! means the same flow can drive a JSON renderer, a test assertion, or nothing.

use crate::flow::FlowEvent;
use crate::types::{Todo, TodoStatus};
use std::io::Write as IoWrite;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/* ------------------------------ color gating ----------------------------- */

fn force_color() -> bool {
    std::env::var("FOCKETCODE_FORCE_COLOR").is_ok()
}

pub fn no_color() -> bool {
    use std::io::IsTerminal;
    !force_color() && (std::env::var("NO_COLOR").is_ok() || !std::io::stdout().is_terminal())
}

fn is_tty() -> bool {
    use std::io::IsTerminal;
    std::io::stdout().is_terminal()
}

fn wrap(code: &str, s: &str) -> String {
    if no_color() {
        s.to_string()
    } else {
        format!("\x1b[{code}m{s}\x1b[0m")
    }
}

pub fn dim(s: &str) -> String {
    wrap("2;37", s)
}
pub fn cyan(s: &str) -> String {
    wrap("36", s)
}
pub fn green(s: &str) -> String {
    wrap("32", s)
}
pub fn red(s: &str) -> String {
    wrap("31", s)
}
pub fn yellow(s: &str) -> String {
    wrap("33", s)
}
pub fn magenta(s: &str) -> String {
    wrap("35", s)
}
pub fn bold(s: &str) -> String {
    wrap("1", s)
}
pub fn italic(s: &str) -> String {
    wrap("3", s)
}

fn stdout_write(s: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(s.as_bytes());
    let _ = out.flush();
}

fn term_cols() -> usize {
    terminal_size::terminal_size()
        .map(|(w, _)| w.0 as usize)
        .unwrap_or(80)
}

/* --------------------------- markdown → ANSI ---------------------------- */

/// Style inline markdown spans: `code`, **bold**, *italic*. Markers are
/// stripped either way (in NO_COLOR the text comes out plain).
pub fn format_inline(s: &str) -> String {
    let re = regex::Regex::new(r"(`[^`\n]+`)|(\*\*[^*\n]+\*\*)|(\*[^*\n]+\*)").unwrap();
    let mut out = String::new();
    let mut last = 0;
    for m in re.find_iter(s) {
        out.push_str(&s[last..m.start()]);
        let tok = m.as_str();
        if tok.starts_with('`') {
            out.push_str(&cyan(&tok[1..tok.len() - 1]));
        } else if tok.starts_with("**") {
            out.push_str(&bold(&tok[2..tok.len() - 2]));
        } else {
            out.push_str(&italic(&tok[1..tok.len() - 1]));
        }
        last = m.end();
    }
    out.push_str(&s[last..]);
    out
}

/// Line-buffered streaming markdown renderer. Feed it raw text deltas; it emits
/// ANSI-styled output for COMPLETE lines only (call [`flush`](Self::flush) for
/// the tail). Handles: ## headers, ``` fences (raw, code-coloured), > quotes,
/// --- rules, and inline code/bold/italic.
pub struct MarkdownStream {
    buf: String,
    in_fence: bool,
}

impl Default for MarkdownStream {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkdownStream {
    pub fn new() -> Self {
        MarkdownStream {
            buf: String::new(),
            in_fence: false,
        }
    }

    /// Push a chunk; returns rendered output for the completed lines.
    pub fn push(&mut self, chunk: &str) -> String {
        self.buf.push_str(chunk);
        let mut out = String::new();
        while let Some(idx) = self.buf.find('\n') {
            let line = self.buf[..idx].to_string();
            self.buf = self.buf[idx + 1..].to_string();
            out.push_str(&self.render_line(&line));
            out.push('\n');
        }
        out
    }

    /// Render any buffered partial line (no trailing newline).
    pub fn flush(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let line = std::mem::take(&mut self.buf);
        self.render_line(&line)
    }

    fn render_line(&mut self, line: &str) -> String {
        let fence_re = regex::Regex::new(r"^\s*```").unwrap();
        if fence_re.is_match(line) {
            self.in_fence = !self.in_fence;
            return dim(line);
        }
        if self.in_fence {
            return cyan(line);
        }
        let header_re = regex::Regex::new(r"^(#{1,6})\s+(.*)$").unwrap();
        if let Some(caps) = header_re.captures(line) {
            return bold(&cyan(&format_inline(&caps[2])));
        }
        let quote_re = regex::Regex::new(r"^\s*>").unwrap();
        if quote_re.is_match(line) {
            let strip = regex::Regex::new(r"^\s*>\s?").unwrap();
            return format!("{}{}", dim("│ "), dim(strip.replace(line, "").as_ref()));
        }
        let rule_re = regex::Regex::new(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$").unwrap();
        if rule_re.is_match(line) {
            return dim(&"─".repeat(24));
        }
        format_inline(line)
    }
}

/* ------------------------------ text utils ------------------------------ */

/// Greedy word-wrap to `width` columns (long words hard-split).
pub fn wrap_text(s: &str, width: usize) -> Vec<String> {
    if s.chars().count() <= width {
        return vec![s.to_string()];
    }
    let mut out: Vec<String> = vec![];
    let mut line = String::new();
    for word in s.split(' ') {
        if !line.is_empty() && line.chars().count() + 1 + word.chars().count() > width {
            out.push(std::mem::take(&mut line));
            line = word.to_string();
        } else {
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        while line.chars().count() > width {
            let head: String = line.chars().take(width).collect();
            out.push(head.clone());
            line = line[head.len()..].to_string();
        }
    }
    if !line.is_empty() {
        out.push(line);
    }
    out
}

/// A thinking segment as a dim, wrapped, guttered block (paragraphs kept).
pub fn render_thinking_block(text: &str) -> String {
    let width = term_cols().saturating_sub(6).max(20);
    let lines: Vec<String> = text
        .trim()
        .split('\n')
        .flat_map(|l| wrap_text(l.trim(), width))
        .collect();
    let mut out = vec![dim("  💭")];
    for l in lines {
        out.push(format!("{}{}", dim("  │ "), dim(&l)));
    }
    out.join("\n") + "\n"
}

/// Tool result body: head `max_lines` under a gutter, then "… N more lines".
pub fn result_body(result: &str, max_lines: usize) -> String {
    if result.trim().is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = result.split('\n').collect();
    let shown = &lines[..lines.len().min(max_lines)];
    let more = lines.len() - shown.len();
    let mut body: Vec<String> = shown
        .iter()
        .map(|l| format!("{}{}", dim("  │ "), dim(l)))
        .collect();
    if more > 0 {
        body.push(dim(&format!(
            "  │ … {more} more line{}",
            if more == 1 { "" } else { "s" }
        )));
    }
    body.join("\n")
}

/// Byte size for result headers: "842B" or "20.0KB".
fn fmt_size(bytes: usize) -> String {
    if bytes >= 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes}B")
    }
}

/* ------------------------------ tool colors ----------------------------- */

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolCategory {
    Read,
    Write,
    Delegate,
}

/// Category drives the tool-call header colour (readability of parallel batches).
pub fn tool_category(name: &str) -> ToolCategory {
    if ["read", "ls", "grep", "task_list", "task_get"].contains(&name) {
        return ToolCategory::Read;
    }
    if ["task", "parallel_tasks"].contains(&name) {
        return ToolCategory::Delegate;
    }
    ToolCategory::Write
}

fn tool_color(name: &str) -> fn(&str) -> String {
    match tool_category(name) {
        ToolCategory::Read => cyan,
        ToolCategory::Delegate => magenta,
        ToolCategory::Write => yellow,
    }
}

/* ------------------------------- renderer ------------------------------- */

/// Format a tool call's arguments for the one-line header.
fn fmt_args(input: &serde_json::Value) -> String {
    let j = serde_json::to_string(input).unwrap_or_else(|_| "{}".to_string());
    if j.chars().count() > 100 {
        format!("{}…", j.chars().take(100).collect::<String>())
    } else {
        j
    }
}

/// A stable fingerprint of a todo list, so re-sending the same list (common
/// with full-replace semantics) doesn't reprint an unchanged panel.
fn todo_fingerprint(todos: &[Todo]) -> String {
    todos
        .iter()
        .map(|t| {
            format!(
                "{}|{}|{}",
                t.status.as_str(),
                t.content,
                t.active_form.clone().unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Render the live task panel (dimmed; the active task stands out in cyan).
fn render_todo_panel(todos: &[Todo]) -> String {
    let done = todos
        .iter()
        .filter(|t| t.status == TodoStatus::Completed)
        .count();
    let header = dim(&format!("  📋 Tasks ({done}/{} done)", todos.len()));
    let mut lines = vec![header];
    for t in todos {
        let mark = match t.status {
            TodoStatus::Completed => dim("☑"),
            TodoStatus::InProgress => cyan("◐"),
            TodoStatus::Pending => dim("☐"),
        };
        // In_progress shows the present-progressive activeForm when available.
        let label = if t.status == TodoStatus::InProgress {
            t.active_form.clone().unwrap_or_else(|| t.content.clone())
        } else {
            t.content.clone()
        };
        let body = if t.status == TodoStatus::InProgress {
            label
        } else {
            dim(&label)
        };
        lines.push(format!("    {mark} {body}"));
    }
    lines.join("\n")
}

/// Braille spinner frames — cycled by the idle indicator while the model warms
/// up (the often-multi-second gap before the first token).
const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

struct SpinnerState {
    frame: usize,
    start: Instant,
    /// Reasoning accumulated so far this turn — replayed each tick so the line
    /// shows live thinking as it streams in.
    live_thinking: String,
}

struct Inner {
    md: MarkdownStream,
    md_open: bool,
    think_buf: String,
    thinking_open: bool,
    last_todo_fingerprint: String,
    spinner: Option<SpinnerState>,
    spinner_gen: u64,
}

/// The default coloured terminal renderer. Clone it freely — clones share the
/// same underlying state (so the spinner task and `on_event` stay coherent).
#[derive(Clone)]
pub struct TerminalRenderer {
    inner: Arc<Mutex<Inner>>,
}

/// Create the default coloured terminal renderer.
pub fn terminal_renderer() -> TerminalRenderer {
    TerminalRenderer {
        inner: Arc::new(Mutex::new(Inner {
            md: MarkdownStream::new(),
            md_open: false,
            think_buf: String::new(),
            thinking_open: false,
            last_todo_fingerprint: String::new(),
            spinner: None,
            spinner_gen: 0,
        })),
    }
}

impl TerminalRenderer {
    /// Emit complete thinking lines (wrapped, guttered); keep the tail buffered.
    fn drain_thinking(inner: &mut Inner, flush_all: bool) {
        if inner.think_buf.is_empty() {
            return; // nothing buffered — don't open a phantom block
        }
        if flush_all {
            inner.think_buf.push('\n');
        }
        while let Some(idx) = inner.think_buf.find('\n') {
            let line = inner.think_buf[..idx].to_string();
            inner.think_buf = inner.think_buf[idx + 1..].to_string();
            if !inner.thinking_open {
                stdout_write(&format!("{}\n", dim("  💭")));
                inner.thinking_open = true;
            }
            let width = term_cols().saturating_sub(6).max(20);
            for l in wrap_text(&line, width) {
                stdout_write(&format!("{}{}\n", dim("  │ "), dim(&l)));
            }
        }
    }

    fn render_spinner_line(inner: &mut Inner) {
        let Some(sp) = inner.spinner.as_mut() else {
            return;
        };
        let glyph = SPINNER[sp.frame % SPINNER.len()];
        sp.frame += 1;
        let secs = sp.start.elapsed().as_secs();
        let elapsed = if secs >= 1 {
            dim(&format!(" {secs}s"))
        } else {
            String::new()
        };
        // Collapse newlines/whitespace so it stays on one terminal line; cap
        // width so a long thought doesn't wrap and scramble the redraw.
        let flat = sp
            .live_thinking
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let max = term_cols().saturating_sub(10).max(20);
        let body = if flat.is_empty() {
            String::new()
        } else if flat.chars().count() > max {
            let skip = flat.chars().count() - max;
            flat.chars().skip(skip).collect()
        } else {
            flat
        };
        let line = if body.is_empty() {
            format!("\r\x1b[K{}{elapsed}", dim(glyph))
        } else {
            format!("\r\x1b[K{}{elapsed} {}", dim(glyph), dim(&body))
        };
        stdout_write(&line);
    }

    fn clear_spinner_locked(inner: &mut Inner) {
        if let Some(sp) = inner.spinner.take() {
            inner.spinner_gen += 1; // invalidate the tick task
            if is_tty() {
                stdout_write("\r\x1b[K"); // erase the indicator line
                // Commit the live reasoning into a persistent 💭 block.
                if !sp.live_thinking.trim().is_empty() {
                    stdout_write(&render_thinking_block(&sp.live_thinking));
                }
            }
        }
    }

    fn start_spinner(&self) {
        if !is_tty() {
            return; // never animate on a non-TTY (pipes/CI)
        }
        let (generation, weak) = {
            let mut inner = self.inner.lock().unwrap();
            Self::clear_spinner_locked(&mut inner);
            inner.spinner = Some(SpinnerState {
                frame: 0,
                start: Instant::now(),
                live_thinking: String::new(),
            });
            inner.spinner_gen += 1;
            Self::render_spinner_line(&mut inner);
            (inner.spinner_gen, Arc::downgrade(&self.inner))
        };
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_millis(80));
            interval.tick().await; // consume the immediate first tick
            loop {
                interval.tick().await;
                let Some(inner_arc) = weak.upgrade() else {
                    break;
                };
                let mut inner = inner_arc.lock().unwrap();
                if inner.spinner.is_none() || inner.spinner_gen != generation {
                    break;
                }
                Self::render_spinner_line(&mut inner);
            }
        });
    }

    /// Close whichever inline stream (assistant text OR thinking) is open.
    fn end_inline_locked(inner: &mut Inner) {
        Self::drain_thinking(inner, true); // flush any partial thinking line
        let tail = inner.md.flush();
        if !tail.is_empty() {
            stdout_write(&tail);
        }
        if inner.md_open || inner.thinking_open || !tail.is_empty() {
            stdout_write("\n");
        }
        inner.md_open = false;
        inner.thinking_open = false;
    }

    pub fn on_event(&self, e: &FlowEvent) {
        let mut inner = self.inner.lock().unwrap();
        // Clear the live indicator before any committed output, but NOT for
        // `thinking` (which feeds the indicator line) or `todos`.
        if !matches!(
            e,
            FlowEvent::TurnStart { .. } | FlowEvent::Thinking { .. } | FlowEvent::Todos { .. }
        ) {
            Self::clear_spinner_locked(&mut inner);
        }
        match e {
            FlowEvent::TurnStart { .. } => {
                // start_spinner locks internally; drop the guard first.
                drop(inner);
                self.start_spinner();
            }
            FlowEvent::Thinking { text } => {
                if inner.spinner.is_some() {
                    let sp = inner.spinner.as_mut().unwrap();
                    sp.live_thinking.push_str(text);
                    Self::render_spinner_line(&mut inner);
                } else {
                    if inner.md_open {
                        let tail = inner.md.flush();
                        if !tail.is_empty() {
                            stdout_write(&format!("{tail}\n"));
                        }
                        inner.md_open = false;
                    }
                    inner.think_buf.push_str(text);
                    Self::drain_thinking(&mut inner, false);
                }
            }
            FlowEvent::Text { text } => {
                if inner.thinking_open {
                    Self::drain_thinking(&mut inner, true);
                    stdout_write("\n");
                    inner.thinking_open = false;
                }
                inner.md_open = true;
                let rendered = inner.md.push(text);
                stdout_write(&rendered);
            }
            FlowEvent::TaskStart { prompt, .. } => {
                Self::end_inline_locked(&mut inner);
                let shown = if prompt.chars().count() > 90 {
                    format!("{}…", prompt.chars().take(90).collect::<String>())
                } else {
                    prompt.clone()
                };
                stdout_write(&format!(
                    "{}{}\n",
                    bold("▸ task"),
                    dim(&format!(" “{shown}”"))
                ));
            }
            FlowEvent::SwarmStart { count, .. } => {
                Self::end_inline_locked(&mut inner);
                stdout_write(&format!(
                    "{}{}\n",
                    bold(&magenta("⊹ swarm")),
                    dim(&format!(" — {count} parallel sub-agent(s)"))
                ));
            }
            FlowEvent::SwarmEnd { count, ms } => {
                stdout_write(&format!(
                    "{}\n",
                    dim(&format!("  ── swarm done ({count} sub-agents, {ms}ms) ──"))
                ));
            }
            FlowEvent::TaskEnd {
                result,
                is_error,
                ms,
                ..
            } => {
                let mark = if *is_error { red("✗") } else { green("✓") };
                let tag = if *is_error {
                    red("[sub-agent error]")
                } else {
                    dim("[sub-agent summary]")
                };
                let body = result_body(result, 8);
                let head = format!(
                    "  {mark} {tag} {}",
                    dim(&format!("({ms}ms · {})", fmt_size(result.len())))
                );
                if body.is_empty() {
                    stdout_write(&format!("{head}\n"));
                } else {
                    stdout_write(&format!("{head}\n{body}\n"));
                }
            }
            FlowEvent::ToolUse { name, input, .. } => {
                Self::end_inline_locked(&mut inner);
                stdout_write(&format!(
                    "{}{}\n",
                    tool_color(name)(&format!("⏵ {name}")),
                    dim(&format!(" {}", fmt_args(input)))
                ));
            }
            FlowEvent::Todos { todos } => {
                let fp = todo_fingerprint(todos);
                if fp == inner.last_todo_fingerprint {
                    return;
                }
                inner.last_todo_fingerprint = fp;
                if todos.is_empty() {
                    return; // cleared — nothing to show
                }
                Self::end_inline_locked(&mut inner);
                stdout_write(&format!("{}\n", render_todo_panel(todos)));
            }
            FlowEvent::ToolEnd {
                result,
                is_error,
                ms,
                ..
            } => {
                let mark = if *is_error { red("✗") } else { green("✓") };
                let tag = if *is_error {
                    red("[error]")
                } else {
                    dim("[result]")
                };
                let body = result_body(result, 8);
                let head = format!(
                    "  {mark} {tag} {}",
                    dim(&format!("({ms}ms · {})", fmt_size(result.len())))
                );
                if body.is_empty() {
                    stdout_write(&format!("{head}\n"));
                } else {
                    stdout_write(&format!("{head}\n{body}\n"));
                }
            }
            FlowEvent::AssistantDone { .. } => {
                Self::end_inline_locked(&mut inner);
            }
            FlowEvent::TurnEnd { tool_rounds } => {
                // Close any open inline stream (an interrupted turn may end
                // mid-text, without an assistant_done to close it).
                Self::end_inline_locked(&mut inner);
                stdout_write(&dim(&format!("  ── {tool_rounds} tool round(s) ──\n")));
                stdout_write("\n");
            }
            FlowEvent::ToolStart { .. } => {}
        }
    }
}
