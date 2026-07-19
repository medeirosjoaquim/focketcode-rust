//! LLM error recovery.
//!
//! Two mechanisms, both last-resort:
//!
//!   - [`classify_llm_error`] sorts a provider failure into retryable
//!     [`LlmErrorKind::Transient`] (rate limits, overload, 5xx, transport
//!     wobbles — retried bounded inside `Decide.exec`, only before the first
//!     streamed token so output never double-prints),
//!     [`LlmErrorKind::ContextOverflow`] (the transcript no longer fits the
//!     model's window — the harness trims and retries once), and
//!     [`LlmErrorKind::Fatal`] (everything else: auth, bad requests, user
//!     cancellation).
//!   - [`trim_transcript_for_overflow`] shrinks the STORED transcript when
//!     overflow struck: request-time elision (`request_prep`) can shape the
//!     wire view but can't keep a session alive once it no longer fits. This
//!     is the deliberate exception to the "transcript untouched" rule.
//!
//! pi and kimi-code solve the same problem with LLM-summary compaction; we
//! keep it stupid simple — no summarization call, just elision + one retry.

use crate::types::{ContentBlock, Message};

/// Broad classification of an LLM failure, derived from its display string.
///
/// Both real clients format HTTP failures as `"{provider} HTTP {status}: {body
/// head}"` and transport failures as `"{provider}: {reqwest error}"`, so
/// substring matching on the lowercase string is sufficient and
/// provider-agnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlmErrorKind {
    /// The request exceeded the model's context window. Not retryable as-is;
    /// the harness trims the transcript and retries the turn once.
    ContextOverflow,
    /// Rate limits, overload, 5xx, timeouts, transport errors. Worth a bounded
    /// retry — but only while nothing has been streamed yet.
    Transient,
    /// Anything else (auth, validation, cancelled by user, ...). Fails the turn.
    Fatal,
}

/// Classify a provider error string (see the module docs for the formats).
pub fn classify_llm_error(msg: &str) -> LlmErrorKind {
    let m = msg.to_ascii_lowercase();
    // Context window overflow: HTTP 413 (request too large) or a provider
    // "too long" body. Checked first — a 413 is a 4xx, but never transient.
    if m.contains("http 413")
        || m.contains("prompt is too long")
        || m.contains("context_length_exceeded")
        || m.contains("maximum context length")
        || m.contains("context window")
        || m.contains("input is too long")
        || m.contains("request too large")
        || m.contains("request_too_large")
        || m.contains("exceeds the context")
    {
        return LlmErrorKind::ContextOverflow;
    }
    // Transient: rate limits, server overload, 5xx, and transport-level
    // failures (reqwest's send/timeout errors carry no HTTP status).
    if m.contains("http 408")
        || m.contains("http 409")
        || m.contains("http 425")
        || m.contains("http 429")
        || m.contains("http 5") // 500..=599, incl. Anthropic's 529 overloaded
        || m.contains("overloaded")
        || m.contains("rate limit")
        || m.contains("rate_limit")
        || m.contains("timed out")
        || m.contains("error sending request")
        || m.contains("connection refused")
        || m.contains("connection reset")
    {
        return LlmErrorKind::Transient;
    }
    LlmErrorKind::Fatal
}

/// The user-message text inserted where turns were elided by
/// [`trim_transcript_for_overflow`]. Doubles as a signal to the model that
/// earlier context is gone.
pub const OVERFLOW_ELISION_MARKER: &str =
    "(older conversation elided after a context-overflow error)";

/// A user message carrying no tool results — a safe cut point. Cutting
/// anywhere else could split a tool_use/tool_result pair, which the
/// Anthropic API rejects.
fn is_clean_user(m: &Message) -> bool {
    m.role == "user"
        && m.content
            .iter()
            .all(|c| !matches!(c, ContentBlock::ToolResult { .. }))
}

/// Drop the oldest ~half of the transcript after a context overflow, keeping
/// the first user message (the original task) and the recent tail. The cut is
/// made only at a clean user boundary (see [`is_clean_user`]) so tool pairs
/// stay intact, and the elided span is replaced by [`OVERFLOW_ELISION_MARKER`].
///
/// Returns `false` when there is nothing safe to trim (transcript too short,
/// or no clean boundary) — the caller then lets the error surface.
pub fn trim_transcript_for_overflow(messages: &mut Vec<Message>) -> bool {
    let n = messages.len();
    if n < 6 {
        return false;
    }
    // Keep messages[0] if it's the original user task.
    let head = usize::from(is_clean_user(&messages[0]));
    // The cut must leave a non-trivial elided span (>= head + 2) and a real
    // tail (<= n - 2). Pick the clean boundary nearest the midpoint.
    let mid = n / 2;
    let cut = (head + 2..=n.saturating_sub(2))
        .filter(|&i| is_clean_user(&messages[i]))
        .min_by_key(|&i| i.abs_diff(mid));
    let Some(cut) = cut else { return false };
    let mut trimmed: Vec<Message> = Vec::with_capacity(head + 1 + (n - cut));
    trimmed.extend_from_slice(&messages[..head]);
    trimmed.push(Message::user_text(OVERFLOW_ELISION_MARKER));
    trimmed.extend_from_slice(&messages[cut..]);
    *messages = trimmed;
    true
}
