//! JSONL session storage — a Claude-Code-style transcript log.
//!
//! One append-only `.jsonl` per session, under a per-project directory:
//!   ~/.focketcode/projects/<encoded-cwd>/<session-id>.jsonl
//!
//! Token discipline: tool_results larger than [`TOOL_RESULT_HISTORY_CAP`] are
//! truncated when persisted. The live (in-memory) transcript keeps full content
//! so the model can work; only the on-disk log for *future resumes* is trimmed.

use crate::types::{ContentBlock, Message};
use std::path::PathBuf;

/// Tool results larger than this are truncated in the persisted log.
pub const TOOL_RESULT_HISTORY_CAP: usize = 4096;

fn projects_dir() -> PathBuf {
    if let Ok(d) = std::env::var("FOCKETCODE_SESSION_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".focketcode")
        .join("projects")
}

/// Encode a cwd into a safe directory name (Claude Code's scheme: '/' → '-').
pub fn encode_cwd(cwd: &str) -> String {
    cwd.replace('/', "-").trim_matches('-').to_string()
}

/// The per-project directory holding that cwd's session `.jsonl` files.
pub fn project_dir(cwd: &str) -> PathBuf {
    projects_dir().join(encode_cwd(cwd))
}

/// Mint a new session id (short uuid, enough to avoid collisions per project).
pub fn new_session_id() -> String {
    use rand::Rng;
    let mut rng = rand::rng();
    // First 8 hex chars of a UUID v4 (same shape as the TS original).
    let bytes: [u8; 16] = rng.random();
    let mut b = bytes;
    b[6] = (b[6] & 0x0f) | 0x40; // version 4
    b[8] = (b[8] & 0x3f) | 0x80; // variant
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )[..8]
        .to_string()
}

/// Truncate oversized tool_result blocks so the history stays cheap to replay.
fn trim_for_history(content: &[ContentBlock]) -> Vec<ContentBlock> {
    content
        .iter()
        .map(|b| match b {
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } if content.chars().count() > TOOL_RESULT_HISTORY_CAP => {
                let head: String = content.chars().take(TOOL_RESULT_HISTORY_CAP).collect();
                let total = content.chars().count();
                ContentBlock::ToolResult {
                    tool_use_id: tool_use_id.clone(),
                    content: format!(
                        "{head}\n…(truncated in history, {total} chars total — re-read for full content)"
                    ),
                    is_error: *is_error,
                }
            }
            other => other.clone(),
        })
        .collect()
}

/// Append messages to a session's JSONL log (one line per message). Creates the
/// project dir + file if missing.
pub fn append_messages(cwd: &str, id: &str, messages: &[Message]) {
    if messages.is_empty() {
        return;
    }
    let dir = project_dir(cwd);
    let _ = std::fs::create_dir_all(&dir);
    let file = dir.join(format!("{id}.jsonl"));
    let ts = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let mut out = String::new();
    for m in messages {
        let entry = serde_json::json!({
            "type": m.role,
            "ts": ts,
            "content": trim_for_history(&m.content),
        });
        out.push_str(&serde_json::to_string(&entry).unwrap_or_default());
        out.push('\n');
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file)
    {
        let _ = f.write_all(out.as_bytes());
    }
}

/// Replay a session's JSONL log into a transcript. Returns [] if none.
pub fn load_transcript(cwd: &str, id: &str) -> Vec<Message> {
    let file = project_dir(cwd).join(format!("{id}.jsonl"));
    let Ok(raw) = std::fs::read_to_string(&file) else {
        return vec![];
    };
    let mut messages = Vec::new();
    for line in raw.split('\n') {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(e) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue; // skip malformed line
        };
        let role = e.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if role != "user" && role != "assistant" {
            continue;
        }
        if let Ok(content) = serde_json::from_value::<Vec<ContentBlock>>(
            e.get("content").cloned().unwrap_or(serde_json::json!([])),
        ) {
            messages.push(Message {
                role: role.to_string(),
                content,
            });
        }
    }
    messages
}

/// Metadata for a session, for the resume picker.
#[derive(Clone, Debug)]
pub struct SessionMeta {
    pub id: String,
    pub updated_at: u64,
    /// Wall-clock size of the log file (bytes).
    pub bytes: u64,
    /// Line count (= persisted messages).
    pub messages: usize,
    /// First user message (truncated) — a human label for the session.
    pub preview: String,
}

/// The first user-text in a transcript, for labelling a session in the picker.
fn extract_preview(messages: &[Message]) -> String {
    for m in messages {
        if m.role != "user" {
            continue;
        }
        let text = m
            .content
            .iter()
            .filter_map(ContentBlock::as_text)
            .collect::<Vec<_>>()
            .join(" ")
            .trim()
            .to_string();
        if !text.is_empty() {
            return if text.chars().count() > 80 {
                format!("{}…", text.chars().take(80).collect::<String>())
            } else {
                text
            };
        }
    }
    "(empty session)".to_string()
}

/// List all sessions for a cwd, newest first.
pub fn list_sessions(cwd: &str) -> Vec<SessionMeta> {
    let dir = project_dir(cwd);
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return vec![];
    };
    let mut out: Vec<SessionMeta> = vec![];
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".jsonl") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let id = name.trim_end_matches(".jsonl").to_string();
        let messages = load_transcript(cwd, &id);
        let updated_at = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        out.push(SessionMeta {
            preview: extract_preview(&messages),
            messages: messages.len(),
            id,
            updated_at,
            bytes: meta.len(),
        });
    }
    out.sort_by_key(|s| std::cmp::Reverse(s.updated_at));
    out
}

/// The most recent session id for a cwd, or None.
pub fn most_recent_session(cwd: &str) -> Option<SessionMeta> {
    list_sessions(cwd).into_iter().next()
}

/// Path to a session file (for display).
pub fn session_file_path(cwd: &str, id: &str) -> PathBuf {
    project_dir(cwd).join(format!("{id}.jsonl"))
}
