//! focketcode — core types.
//!
//! Messages are modelled in Anthropic's native block format. This keeps the
//! Anthropic client a thin adapter and lets the (offline) fake client speak the
//! exact same protocol, so the focket-rs agent loop is exercised identically in
//! demos and in real runs. A non-Anthropic provider translates at its edge.

pub use focket_rs::CancellationToken;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// A boxed future used throughout the callback seams (tools, spawn, confirm).
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/* ------------------------------ messages ------------------------------- */

/// A single content block within a message (Anthropic shape).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    #[serde(rename = "tool_result")]
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
}

impl ContentBlock {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            ContentBlock::Text { text } => Some(text),
            _ => None,
        }
    }
}

/// A chat message. Tool results live inside `role: "user"` turns.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String, // "user" | "assistant"
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn user_text(text: impl Into<String>) -> Self {
        Message {
            role: "user".into(),
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }
    pub fn assistant(content: Vec<ContentBlock>) -> Self {
        Message {
            role: "assistant".into(),
            content,
        }
    }
}

/* ----------------------------- LLM interface ---------------------------- */

/// A tool as advertised to the model (Anthropic tool-call schema).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

/// Streaming deltas emitted by an LLM client during a turn.
#[derive(Clone, Debug)]
pub enum StreamDelta {
    /// Streamed reasoning/thoughts from a reasoning model (e.g. Kimi K3).
    Thinking {
        text: String,
    },
    Text {
        text: String,
    },
    ToolUseStart {
        id: String,
        name: String,
    },
    ToolInputDelta {
        id: String,
        partial_json: String,
    },
    Done {
        stop_reason: String,
    },
}

/// Token usage from a single API call (mirrors Anthropic's usage object).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u64>,
}

/// The fully-assembled assistant turn once streaming completes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssistantTurn {
    pub content: Vec<ContentBlock>,
    pub stop_reason: String, // "end_turn" | "tool_use" | "max_tokens" | ...
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
}

#[derive(Clone, Debug)]
pub struct CompleteRequest {
    pub system: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: Option<u64>,
    pub signal: Option<CancellationToken>,
}

/// The provider abstraction. pi is provider-flexible; so is focketcode.
#[async_trait::async_trait]
pub trait LlmClient: Send + Sync {
    fn name(&self) -> &str;
    async fn complete(
        &self,
        req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, crate::llm::LlmError>;
}

/* ------------------------------- Tool API ------------------------------- */

/// Lifecycle of a tracked sub-task.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
}

impl TodoStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            TodoStatus::Pending => "pending",
            TodoStatus::InProgress => "in_progress",
            TodoStatus::Completed => "completed",
        }
    }
}

/// A single tracked task in the plan the model is working through.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Todo {
    /// What needs doing (imperative, e.g. "Add login endpoint").
    pub content: String,
    pub status: TodoStatus,
    /// Present-progressive form shown while in_progress.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(rename = "activeForm")]
    pub active_form: Option<String>,
}

/// Sub-agent presets for the `task` tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubAgentType {
    General,
    Explore,
}

/// Context handed to every tool execution.
#[derive(Clone, Default)]
pub struct ToolContext {
    /// Working directory the harness runs in.
    pub cwd: String,
    /// Cooperative cancellation signal (threaded from the flow's token).
    pub signal: Option<CancellationToken>,
    /// Stdout sink for live progress (e.g. long-running bash).
    pub stream: Option<Arc<dyn Fn(&str) + Send + Sync>>,
    /// Seam for stateful tools: the `todo` tool calls this to replace the live
    /// task list. The flow wires it to mutate `AgentShared.todos` + emit an event.
    pub update_todos: Option<Arc<dyn Fn(Vec<Todo>) + Send + Sync>>,
    /// Seam for stateful tools: read the CURRENT live task list (pre-replacement).
    pub get_todos: Option<Arc<dyn Fn() -> Vec<Todo> + Send + Sync>>,
    /// Seam for delegation: the `task` tool calls this to run an isolated
    /// sub-agent. Returns the sub-agent's final assistant text (a summary).
    /// The tool passes its own cancellation token along, so ESC/Ctrl+C aborts
    /// the sub-agent cooperatively too.
    pub spawn_sub_agent: Option<
        Arc<
            dyn Fn(String, SubAgentType, Option<CancellationToken>) -> BoxFuture<'static, String>
                + Send
                + Sync,
        >,
    >,
    /// Seam for parallel delegation: the `parallel_tasks` tool calls this to run
    /// N sub-agents concurrently (bounded). One summary per task, in order.
    pub spawn_parallel_sub_agents: Option<
        Arc<
            dyn Fn(Vec<String>, Option<usize>, Option<CancellationToken>) -> BoxFuture<'static, Vec<String>>
                + Send
                + Sync,
        >,
    >,
}

/// The tool implementation signature: JSON args + context → result string the
/// model sees as the tool_result (Err becomes "Error in tool {name}: {msg}").
pub type ToolRun =
    Arc<dyn Fn(Value, ToolContext) -> BoxFuture<'static, Result<String, String>> + Send + Sync>;

/// A tool definition: schema + implementation.
#[derive(Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    /// Whether calls of this tool may run concurrently with other calls in the
    /// same model turn (ported from Claude Code's `isConcurrencySafe`).
    pub concurrency_safe: bool,
    pub run: ToolRun,
}

/* --------------------------- Agent shared state -------------------------- */

/// A pending tool call extracted from an assistant turn.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PendingToolCall {
    pub id: String,
    pub name: String,
    pub input: Value,
}

/// Session token usage. `input_tokens`/`output_tokens` are cumulative across
/// the whole session (for cost); `context_tokens` is the prompt size of the
/// MOST RECENT request — the actual context-window occupancy for the gauge
/// (cumulative input would balloon, since every tool round re-sends the
/// transcript).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub context_tokens: u64,
}

/// The `shared` object threaded through the focket-rs flow for ONE user turn.
/// It accumulates the growing transcript, so the next turn resumes from a
/// richer history. This is the agent's working memory.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentShared {
    /// Full transcript (persistent across turns in a session).
    pub messages: Vec<Message>,
    /// The system prompt (rebuilt per turn; cheap).
    pub system: String,
    /// Tool calls the model just asked for (Decide → RunTools handoff).
    pub pending: Vec<PendingToolCall>,
    /// The latest assembled assistant turn (for rendering).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_turn: Option<AssistantTurn>,
    /// Scratch: how many tool rounds this turn has used (for budgeting).
    pub tool_rounds: usize,
    /// The live task list (kept current by the `todo` tool). Shown to the user.
    pub todos: Vec<Todo>,
    /// Cumulative token usage across the session (input/output).
    pub usage: Usage,
}

impl AgentShared {
    pub fn new(system: String) -> Self {
        AgentShared {
            messages: vec![],
            system,
            pending: vec![],
            last_turn: None,
            tool_rounds: 0,
            todos: vec![],
            usage: Usage::default(),
        }
    }
}

/* --------------------------- Harness settings ---------------------------- */

/// Selection passed into the harness: a provider id + optional model id.
#[derive(Clone, Debug)]
pub struct ModelSelection {
    pub provider: String,
    pub model: Option<String>,
}

#[derive(Clone)]
pub struct HarnessOptions {
    /// Provider id (e.g. "anthropic", "zai-coding", "kimi-coding", "minimax", "fake").
    pub provider: String,
    /// Model id (provider-specific).
    pub model: Option<String>,
    /// Maximum tool rounds per user turn (the agent loop budget).
    pub max_tool_rounds: usize,
    /// Ask for y/n confirmation before each tool call (the HITL seam).
    pub ask: bool,
    /// Tools to enable. Defaults to the built-in set.
    pub tools: Option<Vec<ToolDef>>,
    /// Optional pre-built client (SDK/tests); skips registry key resolution.
    pub client_override: Option<Arc<dyn LlmClient>>,
}
