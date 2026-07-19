//! Customizable status line — a user-configured shell command whose stdout is
//! rendered above the prompt on each turn. Mirrors Claude Code's statusLine:
//! the command receives a JSON context object on stdin and its first line of
//! stdout (ANSI ok) becomes the status line.
//!
//! Contract for user commands:
//!   - stdin:  a single JSON object (see [`StatusLineInput`]).
//!   - stdout: the status line text (first line used; ANSI colors honoured).
//!   - exit 0: success. Non-zero / timeout / error → line skipped silently.

use crate::version::VERSION;
use serde::Serialize;
use serde_json::json;

/// The JSON object piped to a user status-line command on stdin.
#[derive(Clone, Debug, Serialize)]
pub struct StatusLineInput {
    /// focketcode version.
    pub version: String,
    /// A stable per-session id.
    pub session_id: String,
    pub model: StatusLineModel,
    pub provider: StatusLineProvider,
    pub workspace: StatusLineWorkspace,
    /// Cumulative token usage + context-window budget (mirrors Claude Code's
    /// shape so status-line scripts can compute a usage bar).
    pub context_window: StatusLineContextWindow,
}

#[derive(Clone, Debug, Serialize)]
pub struct StatusLineModel {
    pub id: String,
    pub display_name: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct StatusLineProvider {
    pub id: String,
    pub display_name: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct StatusLineWorkspace {
    pub current_dir: String,
    /// Git branch of current_dir, or null when not in a repo.
    pub git_branch: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StatusLineContextWindow {
    /// Cumulative session input tokens (cost), NOT window occupancy.
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    /// The most recent request's prompt size — actual window occupancy. Prefer
    /// this over `total_input_tokens` for a "how full is the context" display.
    pub context_tokens: u64,
    pub context_window_size: Option<u64>,
    pub used_percentage: Option<u64>,
    pub remaining_percentage: Option<u64>,
}

/// Context the caller already has; we fill in git branch cheaply.
#[derive(Clone, Debug)]
pub struct StatusLineCtx {
    pub provider_id: String,
    pub model_id: String,
    pub provider_display_name: String,
    pub cwd: String,
    pub session_id: String,
    pub usage: crate::types::Usage,
    pub context_window: Option<u64>,
}

/// Resolve the current git branch for `cwd` (None if not a repo / git missing /
/// slower than 400ms).
fn git_branch_at(cwd: &str) -> Option<String> {
    let output = std::process::Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    // Cheap timeout: poll wait with a deadline.
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(400);
    let mut child = output;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                let mut s = String::new();
                use std::io::Read;
                child.stdout.take()?.read_to_string(&mut s).ok()?;
                let trimmed = s.trim();
                return if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                };
            }
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    return None;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(_) => return None,
        }
    }
}

/// Build the JSON context object for a status-line command.
pub fn build_status_line_input(ctx: &StatusLineCtx) -> StatusLineInput {
    let size = ctx.context_window;
    // Fullness = the most recent request's prompt size (current window
    // occupancy), not the cumulative session input (which sums every re-sent
    // transcript and would fill the bar far too fast).
    let used_pct = match size {
        Some(s) if s > 0 => {
            Some(((ctx.usage.context_tokens as f64 / s as f64) * 100.0).min(100.0))
        }
        _ => None,
    };
    StatusLineInput {
        version: VERSION.to_string(),
        session_id: ctx.session_id.clone(),
        model: StatusLineModel {
            id: ctx.model_id.clone(),
            display_name: ctx.model_id.clone(),
        },
        provider: StatusLineProvider {
            id: ctx.provider_id.clone(),
            display_name: ctx.provider_display_name.clone(),
        },
        workspace: StatusLineWorkspace {
            current_dir: ctx.cwd.clone(),
            git_branch: git_branch_at(&ctx.cwd),
        },
        context_window: StatusLineContextWindow {
            total_input_tokens: ctx.usage.input_tokens,
            total_output_tokens: ctx.usage.output_tokens,
            context_tokens: ctx.usage.context_tokens,
            context_window_size: size,
            used_percentage: used_pct.map(|p| p.round() as u64),
            remaining_percentage: used_pct.map(|p| (100.0 - p).round() as u64),
        },
    }
}

/// Network/IO budget for a user status-line command. Keep the prompt snappy.
const TIMEOUT_MS: u64 = 1500;

/// Run a user status-line command: pipe `input` as JSON to its stdin, return
/// the first stdout line (ANSI preserved) or None on any failure / non-zero
/// exit. Never panics — a broken status-line command must not break the REPL.
pub async fn run_status_line(command: &str, input: &StatusLineInput) -> Option<String> {
    let json = serde_json::to_string(input).ok()?;
    let mut child = tokio::process::Command::new("/bin/sh")
        .arg("-c")
        .arg(command)
        .current_dir(&input.workspace.current_dir)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        use tokio::io::AsyncWriteExt;
        let _ = stdin.write_all(json.as_bytes()).await;
        let _ = stdin.shutdown().await;
    }
    let out = tokio::time::timeout(
        std::time::Duration::from_millis(TIMEOUT_MS),
        child.wait_with_output(),
    )
    .await
    .ok()?
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.split(['\n', '\r']).next().unwrap_or("");
    if first.is_empty() {
        None
    } else {
        Some(first.to_string())
    }
}

/// The built-in default status line (used when no command is configured): a dim
/// line showing model/provider, cwd basename, the git branch when in a repo,
/// and context usage when the provider lists a context window.
pub fn default_status_line(input: &StatusLineInput) -> String {
    let mut parts: Vec<String> = vec![format!("{}/{}", input.provider.id, input.model.id)];
    let cwd_short = input
        .workspace
        .current_dir
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string();
    parts.push(cwd_short);
    if let Some(branch) = &input.workspace.git_branch {
        parts.push(format!("⎇ {branch}"));
    }
    if let Some(used) = input.context_window.used_percentage {
        parts.push(format!("ctx {used}%"));
    }
    parts.join(" · ")
}

/// Produce the status-line text for a turn. Runs the user command if
/// configured, else the built-in default. Returns None only when the line is
/// disabled (`statusLine === "off"` / empty), so the caller can skip rendering.
pub async fn compute_status_line(command: Option<&str>, ctx: &StatusLineCtx) -> Option<String> {
    let input = build_status_line_input(ctx);
    let cmd = command.unwrap_or("").trim();
    // "off" disables the line entirely. Unset/empty → built-in default.
    // "default" forces it. Anything else is a shell command.
    if cmd == "off" {
        return None;
    }
    if cmd.is_empty() || cmd == "default" {
        return Some(default_status_line(&input));
    }
    match run_status_line(cmd, &input).await {
        Some(line) => Some(line),
        None => Some(default_status_line(&input)),
    }
}

/// JSON representation helper for tests.
#[allow(dead_code)]
pub fn status_line_json(input: &StatusLineInput) -> serde_json::Value {
    json!(input)
}
