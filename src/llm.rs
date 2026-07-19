//! LLM clients + factory.
//!
//! Two real protocols, mirroring opencode's layering:
//!   - [`AnthropicClient`]:        Anthropic-messages wire format. Used by
//!                                 `anthropic`, `kimi-coding`, `minimax`.
//!   - [`OpenAiCompatibleClient`]: OpenAI chat-completions wire format. Used by
//!                                 `zai-coding` (GLM) and any compatible endpoint.
//!   - [`FakeClient`]:             offline; drives the real tool loop.
//!
//! Internally focketcode speaks Anthropic-shape messages; the OpenAI client
//! translates at its edge. [`create_client`] picks the right implementation
//! from a provider profile.

use crate::config::resolve_key;
use crate::providers::{AuthScheme, Protocol, ProviderDef, find_model, get_provider};
use crate::types::{
    AssistantTurn, CompleteRequest, ContentBlock, LlmClient, Message, StreamDelta, TokenUsage,
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/* =============================== errors ================================ */

#[derive(Debug)]
pub enum LlmError {
    /// No API key available for the provider (prompt via /models).
    MissingKey(String),
    UnknownProvider(String),
    Msg(String),
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LlmError::MissingKey(id) => {
                write!(
                    f,
                    "No API key for provider \"{id}\". Run /models to set one."
                )
            }
            LlmError::UnknownProvider(id) => write!(f, "Unknown provider: {id}"),
            LlmError::Msg(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for LlmError {}

impl LlmError {
    pub fn is_missing_key(&self) -> bool {
        matches!(self, LlmError::MissingKey(_))
    }
    pub fn msg(s: impl Into<String>) -> Self {
        LlmError::Msg(s.into())
    }
}

/* =============================== shared ================================ */

/// Options shared by both real clients (endpoint + auth + model).
#[derive(Clone)]
pub struct ClientOpts {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    pub auth_scheme: AuthScheme,
    /// Extra request headers (e.g. Kimi's User-Agent).
    pub headers: Vec<(String, String)>,
    /// Max output tokens per turn.
    pub max_tokens: Option<u64>,
    /// Send `"thinking": {"type": "disabled"}` (Anthropic-protocol only).
    pub disable_thinking: bool,
}

/// Parse a `text/event-stream` byte stream, invoking `on_data(json_str)` for
/// each `data:` line (comments / non-data lines skipped). Returns `true` when
/// the run was cancelled cooperatively via `signal` (Ctrl+C), `false` on a
/// normally-closing or errored stream.
async fn read_sse<S>(
    mut stream: S,
    signal: Option<crate::types::CancellationToken>,
    mut on_data: impl FnMut(String),
) -> bool
where
    S: StreamExt<Item = Result<bytes::Bytes, reqwest::Error>> + Unpin,
{
    let mut buf = String::new();
    loop {
        let next = match &signal {
            Some(sig) => {
                tokio::select! {
                    _ = sig.cancelled() => return true,
                    chunk = stream.next() => chunk,
                }
            }
            None => stream.next().await,
        };
        let Some(Ok(chunk)) = next else { break };
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(nl) = buf.find('\n') {
            let raw_line = buf[..nl].to_string();
            buf = buf[nl + 1..].to_string();
            let line = raw_line.trim_end_matches('\r').trim().to_string();
            if line.is_empty() || line.starts_with(':') || !line.starts_with("data:") {
                continue;
            }
            on_data(line[5..].trim().to_string());
        }
    }
    false
}

/// Shared client-build options: a connect timeout so dead endpoints fail fast,
/// and a per-read timeout so a stalled SSE stream (server goes silent
/// mid-response) errors out instead of hanging the agent loop forever.
fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(120))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/* ============================== Anthropic ============================== */

/// Anthropic-messages client. Works for real Anthropic plus Anthropic-compatible
/// endpoints (Kimi `/coding`, MiniMax `/anthropic`) via `base_url` + `headers`.
pub struct AnthropicClient {
    name: String,
    opts: ClientOpts,
    http: reqwest::Client,
}

impl AnthropicClient {
    pub fn new(opts: ClientOpts, provider_id: &str) -> Self {
        AnthropicClient {
            name: provider_id.to_string(),
            opts,
            http: http_client(),
        }
    }
}

/// Inject Anthropic ephemeral prompt-cache breakpoints into the request body:
/// system prompt, the last tool, and the last content block of the last
/// message. Everything up to the final breakpoint is cached server-side (~5m
/// TTL), so consecutive agent-loop steps re-send only the fresh tail instead
/// of the full transcript. Only applied for the real `anthropic` provider —
/// Anthropic-compatible endpoints (kimi-coding, minimax) rely on their own
/// server-side caching and may reject unknown fields.
fn apply_cache_breakpoints(body: &mut Value) {
    let ephemeral = serde_json::json!({"type": "ephemeral"});
    if let Some(sys) = body.get("system").and_then(Value::as_str).map(str::to_string) {
        body["system"] = serde_json::json!([{
            "type": "text",
            "text": sys,
            "cache_control": ephemeral,
        }]);
    }
    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        if let Some(last) = tools.last_mut() {
            last["cache_control"] = ephemeral.clone();
        }
    }
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        if let Some(block) = messages
            .last_mut()
            .and_then(|m| m.get_mut("content"))
            .and_then(Value::as_array_mut)
            .and_then(|c| c.last_mut())
        {
            block["cache_control"] = ephemeral;
        }
    }
}

#[async_trait::async_trait]
impl LlmClient for AnthropicClient {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        let mut body = json!({
            "model": self.opts.model,
            "max_tokens": req.max_tokens.or(self.opts.max_tokens).unwrap_or(4096),
            "system": req.system,
            "tools": req.tools,
            "messages": req.messages,
            "stream": true,
        });
        if self.opts.disable_thinking {
            body["thinking"] = json!({"type": "disabled"});
        }
        if self.name == "anthropic" {
            apply_cache_breakpoints(&mut body);
        }
        let url = format!("{}/v1/messages", self.opts.base_url.trim_end_matches('/'));
        let mut rb = self
            .http
            .post(&url)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .header("anthropic-version", "2023-06-01");
        match self.opts.auth_scheme {
            AuthScheme::XApiKey => rb = rb.header("x-api-key", &self.opts.api_key),
            AuthScheme::Bearer => {
                rb = rb.header("authorization", format!("Bearer {}", self.opts.api_key))
            }
        }
        for (k, v) in &self.opts.headers {
            rb = rb.header(k, v);
        }
        let resp = rb
            .json(&body)
            .send()
            .await
            .map_err(|e| LlmError::msg(format!("{}: {e}", self.name)))?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            let head: String = text.chars().take(300).collect();
            return Err(LlmError::msg(format!(
                "{} HTTP {status}: {head}",
                self.name
            )));
        }

        // Accumulate content blocks by stream index.
        #[derive(Default)]
        struct BlockAcc {
            kind: String,
            id: String,
            name: String,
            text: String,
            thinking: String,
            signature: String,
            input_buf: String,
        }
        let mut blocks: Vec<BlockAcc> = Vec::new();
        let mut stop_reason: Option<String> = None;
        let mut usage: Option<TokenUsage> = None;

        let cancelled_sse = read_sse(resp.bytes_stream(), req.signal.clone(), |data| {
            let Ok(ev) = serde_json::from_str::<Value>(&data) else {
                return;
            };
            let ty = ev.get("type").and_then(Value::as_str).unwrap_or("");
            match ty {
                "message_start" => {
                    if let Some(u) = ev.pointer("/message/usage") {
                        usage = Some(TokenUsage {
                            input_tokens: u
                                .get("input_tokens")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            output_tokens: u
                                .get("output_tokens")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            cache_creation_input_tokens: u
                                .get("cache_creation_input_tokens")
                                .and_then(Value::as_u64),
                            cache_read_input_tokens: u
                                .get("cache_read_input_tokens")
                                .and_then(Value::as_u64),
                        });
                    }
                }
                "content_block_start" => {
                    let idx = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let block = ev.get("content_block").cloned().unwrap_or(json!({}));
                    let kind = block
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    while blocks.len() <= idx {
                        blocks.push(BlockAcc::default());
                    }
                    let acc = &mut blocks[idx];
                    acc.kind = kind.clone();
                    if kind == "tool_use" {
                        acc.id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        acc.name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        on_delta(StreamDelta::ToolUseStart {
                            id: acc.id.clone(),
                            name: acc.name.clone(),
                        });
                    }
                }
                "content_block_delta" => {
                    let idx = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let delta = ev.get("delta").cloned().unwrap_or(json!({}));
                    let dty = delta.get("type").and_then(Value::as_str).unwrap_or("");
                    match dty {
                        "text_delta" => {
                            let text = delta.get("text").and_then(Value::as_str).unwrap_or("");
                            if let Some(acc) = blocks.get_mut(idx) {
                                acc.text.push_str(text);
                            }
                            on_delta(StreamDelta::Text {
                                text: text.to_string(),
                            });
                        }
                        "thinking_delta" => {
                            let thinking =
                                delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                            if let Some(acc) = blocks.get_mut(idx) {
                                acc.thinking.push_str(thinking);
                            }
                            on_delta(StreamDelta::Thinking {
                                text: thinking.to_string(),
                            });
                        }
                        "input_json_delta" => {
                            if let Some(pj) = delta.get("partial_json").and_then(Value::as_str) {
                                if let Some(acc) = blocks.get_mut(idx) {
                                    acc.input_buf.push_str(pj);
                                }
                            }
                        }
                        "signature_delta" => {
                            if let Some(sig) = delta.get("signature").and_then(Value::as_str) {
                                if let Some(acc) = blocks.get_mut(idx) {
                                    acc.signature.push_str(sig);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                "message_delta" => {
                    if let Some(sr) = ev.pointer("/delta/stop_reason").and_then(Value::as_str) {
                        stop_reason = Some(sr.to_string());
                    }
                    if let Some(out) = ev.pointer("/usage/output_tokens").and_then(Value::as_u64) {
                        if let Some(u) = usage.as_mut() {
                            u.output_tokens = out;
                        } else {
                            usage = Some(TokenUsage {
                                input_tokens: 0,
                                output_tokens: out,
                                cache_creation_input_tokens: None,
                                cache_read_input_tokens: None,
                            });
                        }
                    }
                }
                _ => {}
            }
        })
        .await;
    if cancelled_sse {
        return Err(LlmError::msg("cancelled by user (Ctrl+C)"));
    }

        let mut content: Vec<ContentBlock> = Vec::new();
        for acc in blocks {
            match acc.kind.as_str() {
                "text" => content.push(ContentBlock::Text { text: acc.text }),
                "thinking" => content.push(ContentBlock::Thinking {
                    thinking: acc.thinking,
                    signature: if acc.signature.is_empty() {
                        None
                    } else {
                        Some(acc.signature)
                    },
                }),
                "tool_use" => {
                    let input = if acc.input_buf.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(&acc.input_buf).unwrap_or(json!({}))
                    };
                    content.push(ContentBlock::ToolUse {
                        id: acc.id,
                        name: acc.name,
                        input,
                    });
                }
                _ => {}
            }
        }

        let stop_reason = stop_reason.unwrap_or_else(|| "end_turn".into());
        on_delta(StreamDelta::Done {
            stop_reason: stop_reason.clone(),
        });
        Ok(AssistantTurn {
            content,
            stop_reason,
            usage,
        })
    }
}

/* =========================== OpenAI-compatible ========================== */

/// OpenAI chat-completions client (streaming + tool calls). Used by z.ai/GLM
/// and any OpenAI-compatible coding plan. Translates focketcode's
/// Anthropic-shape internal messages to/from the OpenAI wire format.
pub struct OpenAiCompatibleClient {
    name: String,
    opts: ClientOpts,
    http: reqwest::Client,
}

impl OpenAiCompatibleClient {
    pub fn new(opts: ClientOpts, provider_id: &str) -> Self {
        OpenAiCompatibleClient {
            name: provider_id.to_string(),
            opts,
            http: http_client(),
        }
    }
}

/// Convert focketcode (Anthropic-shape) messages → OpenAI chat messages.
fn to_openai_messages(system: &str, messages: &[Message]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    if !system.is_empty() {
        out.push(json!({"role": "system", "content": system}));
    }
    for m in messages {
        if m.role == "assistant" {
            let text: String = m.content.iter().filter_map(ContentBlock::as_text).collect();
            let tool_calls: Vec<Value> = m
                .content
                .iter()
                .filter_map(|c| match c {
                    ContentBlock::ToolUse { id, name, input } => Some(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": serde_json::to_string(input).unwrap_or("{}".into()),
                        }
                    })),
                    _ => None,
                })
                .collect();
            let mut msg = json!({
                "role": "assistant",
                "content": if text.is_empty() { Value::Null } else { json!(text) },
            });
            if !tool_calls.is_empty() {
                msg["tool_calls"] = json!(tool_calls);
            }
            out.push(msg);
        } else {
            // User turn: split text vs tool_results. OpenAI models tool results
            // as separate `role: "tool"` messages keyed by tool_call_id.
            for c in &m.content {
                if let ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } = c
                {
                    out.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": content,
                    }));
                }
            }
            let texts: Vec<&str> = m.content.iter().filter_map(ContentBlock::as_text).collect();
            if !texts.is_empty() {
                out.push(json!({"role": "user", "content": texts.join("\n")}));
            }
        }
    }
    out
}

#[async_trait::async_trait]
impl LlmClient for OpenAiCompatibleClient {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        if self.opts.base_url.is_empty() {
            return Err(LlmError::msg("OpenAI-compatible client requires baseURL."));
        }
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect();
        let mut body = json!({
            "model": self.opts.model,
            "messages": to_openai_messages(&req.system, &req.messages),
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": req.max_tokens.or(self.opts.max_tokens).unwrap_or(4096),
            "stream": true,
            // Ask the endpoint to include token usage in the final stream chunk.
            "stream_options": {"include_usage": true},
        });
        // Turn off model reasoning where it's a liability: GLM's chain-of-thought
        // shares the `max_tokens` budget and can run for minutes, starving (or
        // fully consuming) the output budget so the turn ends with no content.
        // Zhipu accepts `thinking: {type: disabled}` on the OpenAI-compatible
        // endpoint. See `providers::disable_thinking`.
        if self.opts.disable_thinking {
            body["thinking"] = json!({"type": "disabled"});
        }
        let url = format!(
            "{}/chat/completions",
            self.opts.base_url.trim_end_matches('/')
        );
        let mut rb = self
            .http
            .post(&url)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream");
        match self.opts.auth_scheme {
            AuthScheme::XApiKey => rb = rb.header("x-api-key", &self.opts.api_key),
            AuthScheme::Bearer => {
                rb = rb.header("authorization", format!("Bearer {}", self.opts.api_key))
            }
        }
        for (k, v) in &self.opts.headers {
            rb = rb.header(k, v);
        }
        let resp = rb
            .json(&body)
            .send()
            .await
            .map_err(|e| LlmError::msg(format!("{}: {e}", self.name)))?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            let head: String = text.chars().take(300).collect();
            return Err(LlmError::msg(format!(
                "{} HTTP {status}: {head}",
                self.name
            )));
        }

        // Accumulate streamed tool calls by index (OpenAI sends args in chunks).
        #[derive(Clone, Default)]
        struct ToolCallAcc {
            id: String,
            name: String,
            arg_buf: String,
        }
        let mut tool_calls: std::collections::BTreeMap<u64, ToolCallAcc> =
            std::collections::BTreeMap::new();
        let mut text_parts: Vec<String> = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut usage: Option<TokenUsage> = None;

        let cancelled_sse = read_sse(resp.bytes_stream(), req.signal.clone(), |data| {
            if data == "[DONE]" {
                return;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(&data) else {
                return;
            };
            // OpenAI-compatible endpoints report usage in the final chunk (when
            // stream_options.include_usage is set) or not at all.
            if let Some(u) = chunk.get("usage").filter(|u| u.is_object()) {
                usage = Some(TokenUsage {
                    input_tokens: u
                        .get("prompt_tokens")
                        .or_else(|| u.get("input_tokens"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    output_tokens: u
                        .get("completion_tokens")
                        .or_else(|| u.get("output_tokens"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                    cache_creation_input_tokens: None,
                    cache_read_input_tokens: None,
                });
            }
            let Some(choice) = chunk
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            else {
                return;
            };
            let delta = choice.get("delta").cloned().unwrap_or(json!({}));
            // Reasoning models (e.g. GLM) stream their chain-of-thought in
            // `reasoning_content` (some proxies use `reasoning`) BEFORE any
            // `content`. Surface it as a Thinking delta so a long reasoning
            // phase shows progress instead of looking like a hang. (flow only
            // forwards these when the model is flagged `reasoning`.)
            if let Some(rc) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                on_delta(StreamDelta::Thinking {
                    text: rc.to_string(),
                });
            }
            if let Some(content) = delta.get("content").and_then(Value::as_str) {
                if !content.is_empty() {
                    text_parts.push(content.to_string());
                    on_delta(StreamDelta::Text {
                        text: content.to_string(),
                    });
                }
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in calls {
                    let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
                    let entry = tool_calls.entry(idx).or_insert_with(|| ToolCallAcc {
                        id: tc
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("call_{idx}")),
                        name: String::new(),
                        arg_buf: String::new(),
                    });
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        entry.id = id.to_string();
                    }
                    let mut named = false;
                    if let Some(name) = tc.pointer("/function/name").and_then(Value::as_str) {
                        entry.name.push_str(name);
                        named = true;
                    }
                    if let Some(args) = tc.pointer("/function/arguments").and_then(Value::as_str) {
                        entry.arg_buf.push_str(args);
                    }
                    if named {
                        on_delta(StreamDelta::ToolUseStart {
                            id: entry.id.clone(),
                            name: entry.name.clone(),
                        });
                    }
                }
            }
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                finish_reason = fr.to_string();
            }
        })
        .await;
    if cancelled_sse {
        return Err(LlmError::msg("cancelled by user (Ctrl+C)"));
    }

        // Assemble into Anthropic-shape ContentBlocks.
        let mut blocks: Vec<ContentBlock> = Vec::new();
        let text = text_parts.join("");
        if !text.is_empty() {
            blocks.push(ContentBlock::Text { text });
        }
        for (_, tc) in tool_calls {
            let input = if tc.arg_buf.is_empty() {
                json!({})
            } else {
                // malformed JSON — surface raw for debugging
                serde_json::from_str(&tc.arg_buf).unwrap_or_else(|_| json!({"_raw": tc.arg_buf}))
            };
            blocks.push(ContentBlock::ToolUse {
                id: tc.id,
                name: tc.name,
                input,
            });
        }

        let stop_reason = if finish_reason == "tool_calls" {
            "tool_use"
        } else {
            "end_turn"
        }
        .to_string();
        on_delta(StreamDelta::Done {
            stop_reason: stop_reason.clone(),
        });
        Ok(AssistantTurn {
            content: blocks,
            stop_reason,
            usage,
        })
    }
}

/* ================================= fake ================================= */

/// Offline "model" that never calls a real API. It parses the last user message
/// for keywords and emits plausible tool calls, so the focket-rs agent loop
/// (Decide → RunTools → Decide …) runs for real and the harness is demoable
/// with no key.
pub struct FakeClient {
    call_count: AtomicU64,
}

impl FakeClient {
    pub fn new() -> Self {
        FakeClient {
            call_count: AtomicU64::new(0),
        }
    }

    fn tool_turn(
        &self,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        name: &str,
        input: Value,
        narration: &str,
    ) -> AssistantTurn {
        let count = self.call_count.load(Ordering::SeqCst);
        let id = format!("toolu_fake_{count}_{}", random_base36(5));
        on_delta(StreamDelta::Text {
            text: format!("{narration}\n\n"),
        });
        on_delta(StreamDelta::ToolUseStart {
            id: id.clone(),
            name: name.to_string(),
        });
        on_delta(StreamDelta::ToolInputDelta {
            id: id.clone(),
            partial_json: serde_json::to_string(&input).unwrap_or_default(),
        });
        on_delta(StreamDelta::Done {
            stop_reason: "tool_use".into(),
        });
        AssistantTurn {
            content: vec![
                ContentBlock::Text {
                    text: narration.to_string(),
                },
                ContentBlock::ToolUse {
                    id,
                    name: name.to_string(),
                    input,
                },
            ],
            stop_reason: "tool_use".into(),
            usage: None,
        }
    }
}

impl Default for FakeClient {
    fn default() -> Self {
        Self::new()
    }
}

/// Random lowercase base36 chars (the `Math.random().toString(36)` analogue).
pub fn random_base36(n: usize) -> String {
    use rand::Rng;
    const ALPHABET: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut rng = rand::rng();
    (0..n)
        .map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char)
        .collect()
}

#[async_trait::async_trait]
impl LlmClient for FakeClient {
    fn name(&self) -> &str {
        "fake"
    }

    async fn complete(
        &self,
        req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        self.call_count.fetch_add(1, Ordering::SeqCst);

        let last_user = req.messages.iter().rev().find(|m| m.role == "user");
        let prompt = last_user
            .map(|m| {
                m.content
                    .iter()
                    .filter_map(ContentBlock::as_text)
                    .collect::<Vec<_>>()
                    .join("\n")
                    .to_lowercase()
            })
            .unwrap_or_default();
        let has_tool_result = last_user
            .map(|m| {
                m.content
                    .iter()
                    .any(|c| matches!(c, ContentBlock::ToolResult { .. }))
            })
            .unwrap_or(false);

        let wants_ls = regex::Regex::new(r"list|ls|what'?s in|show (me )?(the )?(files|dir)")
            .unwrap()
            .is_match(&prompt);
        let wants_read = regex::Regex::new(r"\bread\b|show (me )?(the )?(contents?|file)|cat\b")
            .unwrap()
            .is_match(&prompt);
        let wants_bash = regex::Regex::new(r"\brun\b|execute|bash|\$|command")
            .unwrap()
            .is_match(&prompt);

        if !has_tool_result {
            if wants_ls {
                return Ok(self.tool_turn(
                    on_delta,
                    "ls",
                    json!({"path": "."}),
                    "Listing the current directory.",
                ));
            }
            if wants_read {
                let m = regex::Regex::new(r"([\w./-]+\.\w+)")
                    .unwrap()
                    .captures(&prompt)
                    .and_then(|c| c.get(1).map(|g| g.as_str().to_string()));
                let file = m.unwrap_or_else(|| "README.md".to_string());
                return Ok(self.tool_turn(
                    on_delta,
                    "read",
                    json!({"path": file}),
                    &format!("Reading {file}."),
                ));
            }
            if wants_bash {
                let m = regex::Regex::new(r"(?:run|execute|bash|\$)\s*(.+)")
                    .unwrap()
                    .captures(&prompt)
                    .and_then(|c| c.get(1).map(|g| g.as_str().trim().to_string()));
                let command = m
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "ls -la".to_string());
                return Ok(self.tool_turn(
                    on_delta,
                    "bash",
                    json!({"command": command}),
                    &format!("Running: {command}"),
                ));
            }
        }

        let summary = if has_tool_result {
            let results: Vec<&str> = last_user
                .map(|m| {
                    m.content
                        .iter()
                        .filter_map(|c| match c {
                            ContentBlock::ToolResult { content, .. } => Some(content.as_str()),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let joined = results.join("\n\n");
            let preview = if joined.chars().count() > 400 {
                format!(
                    "{} …(truncated)",
                    joined.chars().take(400).collect::<String>()
                )
            } else {
                joined
            };
            format!(
                "Here's what I found:\n\n```\n{preview}\n```\n\nLet me know if you'd like me to dig deeper.\n{}",
                crate::continuation::COMPLETION_MARKER
            )
        } else {
            format!(
                "Done. I'm the offline fake model (provider=fake). Ask me to `list files`, \
                 `read <file>`, or `run <command>` and I'll drive the tool loop for real. \
                 Use /models to connect a real provider (Z.AI / Kimi / MiniMax / Anthropic).\n{}",
                crate::continuation::COMPLETION_MARKER
            )
        };
        on_delta(StreamDelta::Text {
            text: summary.clone(),
        });
        on_delta(StreamDelta::Done {
            stop_reason: "end_turn".into(),
        });
        Ok(AssistantTurn {
            content: vec![ContentBlock::Text { text: summary }],
            stop_reason: "end_turn".into(),
            usage: None,
        })
    }
}

/* ============================== factory ================================ */

/// Build the right client for a provider profile. Resolves the key from config
/// or env; returns [`LlmError::MissingKey`] if none is available so the caller
/// can prompt (the /models flow) rather than crash.
pub fn create_client(
    provider_id: &str,
    model: &str,
    key: Option<&str>,
) -> Result<Arc<dyn LlmClient>, LlmError> {
    let provider = get_provider(provider_id)
        .ok_or_else(|| LlmError::UnknownProvider(provider_id.to_string()))?;

    if provider.protocol == Protocol::Fake {
        return Ok(Arc::new(FakeClient::new()));
    }

    let api_key = match key {
        Some(k) => k.to_string(),
        None => resolve_key(provider.id).ok_or_else(|| LlmError::MissingKey(provider.id.into()))?,
    };
    let opts = ClientOpts {
        api_key,
        base_url: provider.base_url.to_string(),
        model: model.to_string(),
        auth_scheme: provider.auth_scheme,
        headers: provider
            .headers
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
        // The catalog's per-model cap (`.max(...)` in providers.rs), if any —
        // otherwise every request silently fell back to the 4096-token default
        // below, starving reasoning models (whose thinking eats the same
        // budget) of room to ever reach text/tool_use output.
        max_tokens: find_model(provider, model).and_then(|m| m.max_tokens),
        disable_thinking: find_model(provider, model).is_some_and(|m| m.disable_thinking),
    };

    Ok(match provider.protocol {
        Protocol::Anthropic => Arc::new(AnthropicClient::new(opts, provider.id)),
        Protocol::OpenAi => Arc::new(OpenAiCompatibleClient::new(opts, provider.id)),
        Protocol::Fake => unreachable!(),
    })
}

/// Used by the picker to construct a client for a possibly-extended provider.
#[allow(dead_code)]
pub fn create_client_for(
    provider: &ProviderDef,
    model: &str,
    key: Option<&str>,
) -> Result<Arc<dyn LlmClient>, LlmError> {
    create_client(provider.id, model, key)
}
