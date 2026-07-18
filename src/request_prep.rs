//! Request-time context preparation (token savings).
//!
//! Pure, deterministic transforms applied to the outgoing message list right
//! before each LLM call. The stored transcript is NEVER mutated — sessions,
//! `/undo`-style flows and the renderer all keep the original content; only
//! the wire view is shaped:
//!
//! 1. **Thinking stripping** — `Thinking` blocks are dropped from assistant
//!    messages. The model's reasoning is still streamed live to the renderer
//!    and still persisted in the transcript, but it is not replayed into every
//!    subsequent request (a large input-token cost on thinking models).
//!    focketcode never sends a `thinking` request parameter, so no provider
//!    requires the blocks back.
//! 2. **Stale tool-result elision** — tool results older than a recency window
//!    (and at least `min_chars` long) are replaced with a short marker. Without
//!    this, every stale `read`/`bash` output is re-sent on every step for the
//!    whole session.
//! 3. **Duplicate tool-result elision** — an older result byte-identical to a
//!    newer one (e.g. re-reading an unchanged file) is replaced with a marker
//!    regardless of the recency window; the fresh copy stays.
//!
//! Determinism is deliberate: the output is a pure function of the input, so
//! provider-side prompt caches stay valid until a result actually crosses the
//! recency cutoff.
//!
//! Env overrides (read lazily, like the rest of focketcode):
//!   - `FOCKETCODE_ELIDE_OFF`         — truthy disables elision + thinking strip
//!   - `FOCKETCODE_ELIDE_KEEP_RECENT` — tool results kept verbatim (default 8)
//!   - `FOCKETCODE_ELIDE_MIN_CHARS`   — min size before elision (default 2000)

use crate::types::{ContentBlock, Message};

pub const STALE_TOOL_RESULT_MARKER: &str =
    "[Old tool result content cleared to reduce context. Re-run the tool if you need this output again.]";
pub const DUPLICATE_TOOL_RESULT_MARKER: &str =
    "[Duplicate tool result cleared — an identical newer result remains in context.]";

pub const DEFAULT_KEEP_RECENT: usize = 8;
pub const DEFAULT_MIN_CHARS: usize = 2000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElisionConfig {
    /// Master switch (thinking strip + elision). Default: true.
    pub enabled: bool,
    /// Number of most-recent tool-result blocks kept verbatim. Default: 8.
    pub keep_recent: usize,
    /// Only results with at least this many chars are elided. Default: 2000.
    pub min_chars: usize,
    /// Elide older results byte-identical to a newer one. Default: true.
    pub elide_duplicates: bool,
}

impl Default for ElisionConfig {
    fn default() -> Self {
        ElisionConfig {
            enabled: true,
            keep_recent: DEFAULT_KEEP_RECENT,
            min_chars: DEFAULT_MIN_CHARS,
            elide_duplicates: true,
        }
    }
}

impl ElisionConfig {
    /// Read the lazy env overrides on top of the defaults.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("FOCKETCODE_ELIDE_OFF") {
            if matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on") {
                cfg.enabled = false;
            }
        }
        if let Ok(v) = std::env::var("FOCKETCODE_ELIDE_KEEP_RECENT") {
            if let Ok(n) = v.parse::<usize>() {
                cfg.keep_recent = n;
            }
        }
        if let Ok(v) = std::env::var("FOCKETCODE_ELIDE_MIN_CHARS") {
            if let Ok(n) = v.parse::<usize>() {
                cfg.min_chars = n;
            }
        }
        cfg
    }
}

/// Prepare the wire view of `messages` using env-derived config.
pub fn prepare_request_messages_auto(messages: &[Message]) -> Vec<Message> {
    prepare_request_messages(messages, &ElisionConfig::from_env())
}

/// Prepare the wire view of `messages`: strip thinking, elide stale and
/// duplicate tool results. Returns a fresh Vec; the input is untouched.
pub fn prepare_request_messages(messages: &[Message], config: &ElisionConfig) -> Vec<Message> {
    if !config.enabled {
        return messages.to_vec();
    }

    // 1. Strip thinking blocks from assistant messages; drop assistant
    //    messages left with no content at all (consecutive same-role messages
    //    are accepted by both Anthropic and OpenAI-compatible APIs).
    let mut out: Vec<Message> = Vec::with_capacity(messages.len());
    for m in messages {
        if m.role != "assistant" {
            out.push(m.clone());
            continue;
        }
        let content: Vec<ContentBlock> = m
            .content
            .iter()
            .filter(|c| !matches!(c, ContentBlock::Thinking { .. }))
            .cloned()
            .collect();
        if content.is_empty() {
            continue;
        }
        out.push(Message {
            role: m.role.clone(),
            content,
        });
    }

    // 2. Locate every tool-result block (message index, block index).
    let mut spots: Vec<(usize, usize)> = vec![];
    for (mi, m) in out.iter().enumerate() {
        for (bi, b) in m.content.iter().enumerate() {
            if matches!(b, ContentBlock::ToolResult { .. }) {
                spots.push((mi, bi));
            }
        }
    }
    if spots.is_empty() {
        return out;
    }
    // The last `keep_recent` tool results are protected from stale elision
    // (duplicate elision may still apply — a newer copy exists).
    let protected_from = spots.len().saturating_sub(config.keep_recent);

    let content_of = |mi: usize, bi: usize| -> &str {
        match &out[mi].content[bi] {
            ContentBlock::ToolResult { content, .. } => content.as_str(),
            _ => "",
        }
    };

    let mut markers: std::collections::HashMap<(usize, usize), &str> =
        std::collections::HashMap::new();

    // 3. Duplicate pass: hash each elidable result; any non-newest occurrence
    //    of the same content is replaced, regardless of recency.
    if config.elide_duplicates {
        let mut newest_by_hash: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::new();
        for (ord, (mi, bi)) in spots.iter().enumerate() {
            let text = content_of(*mi, *bi);
            if text.len() < config.min_chars {
                continue;
            }
            let h = crate::tasks::fnv1a32_utf16(text);
            newest_by_hash
                .entry(h)
                .and_modify(|e| *e = ord.max(*e))
                .or_insert(ord);
        }
        for (ord, (mi, bi)) in spots.iter().enumerate() {
            let text = content_of(*mi, *bi);
            if text.len() < config.min_chars {
                continue;
            }
            let h = crate::tasks::fnv1a32_utf16(text);
            if newest_by_hash.get(&h).is_some_and(|n| *n != ord) {
                markers.insert((*mi, *bi), DUPLICATE_TOOL_RESULT_MARKER);
            }
        }
    }

    // 4. Stale pass: elide sizable results outside the recency window.
    for (ord, (mi, bi)) in spots.iter().enumerate() {
        if ord >= protected_from || markers.contains_key(&(*mi, *bi)) {
            continue;
        }
        if content_of(*mi, *bi).len() >= config.min_chars {
            markers.insert((*mi, *bi), STALE_TOOL_RESULT_MARKER);
        }
    }

    for ((mi, bi), marker) in markers {
        if let ContentBlock::ToolResult { content, .. } = &mut out[mi].content[bi] {
            *content = marker.to_string();
        }
    }
    out
}
