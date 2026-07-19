//! The agent loop, as a focket-rs graph.
//!
//! This is the structural core of the harness — exactly pi's "model ↔ tools"
//! cycle, expressed as two nodes wired into a cycle:
//!
//! ```text
//!      ┌─────────────────────────── tools ───────────────────────────┐
//!      ▼                                                              │
//!    Decide ──────────── done (no tool calls) ─────────► (terminate)  │
//!      ▲                                                              │
//!      └────────────────── RunTools (default edge) ───────────────────┘
//! ```
//!
//!   • `Decide`   (Node): one LLM turn. Streams tokens; if the model asks for
//!                        tools, hands the pending calls to RunTools.
//!   • `RunTools` (Node): partitions the calls by concurrency-safety —
//!                        read-only batches run concurrently, mutating calls
//!                        serially — then folds results back into the
//!                        transcript and loops.
//!
//! focket-rs's `max_steps` cycle guard replaces pi's "don't loop forever"
//! logic, and its first-class `CancellationToken` is what ESC/Ctrl+C cancels.
//! Streaming/permission/tracing plug in via constructor-injected [`FlowDeps`]
//! (emit/confirm closures), not the engine's hooks.

use crate::types::{
    AgentShared, AssistantTurn, BoxFuture, CompleteRequest, ContentBlock, LlmClient, Message,
    PendingToolCall, StreamDelta, SubAgentType, Todo, ToolContext, ToolDef, ToolSpec,
};
use focket_rs::{
    CancellationToken, Flow, FlowError, FlowNode, ForkJoin, ForkJoinOps, NodeCore, NodeRef,
    NodeRunExt, Result, Shared, impl_node_core,
};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

/* ------------------------------ flow events ------------------------------ */

/// Structured events the flow emits for the renderer (decoupled from IO).
#[derive(Clone, Debug)]
pub enum FlowEvent {
    TurnStart {
        reasoning: bool,
    },
    Thinking {
        text: String,
    },
    Text {
        text: String,
    },
    Todos {
        todos: Vec<Todo>,
    },
    TaskStart {
        id: String,
        prompt: String,
    },
    TaskEnd {
        id: String,
        result: String,
        is_error: bool,
        ms: u64,
    },
    SwarmStart {
        count: usize,
        prompts: Vec<String>,
    },
    SwarmEnd {
        count: usize,
        ms: u64,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolStart {
        id: String,
    },
    ToolEnd {
        id: String,
        result: String,
        is_error: bool,
        ms: u64,
    },
    AssistantDone {
        stop_reason: String,
    },
    TurnEnd {
        tool_rounds: usize,
    },
}

/// Per-tool confirm callback for the HITL seam. Return true to allow.
pub type ConfirmFn = Arc<dyn Fn(PendingToolCall) -> BoxFuture<'static, bool> + Send + Sync>;

pub type EmitFn = Arc<dyn Fn(FlowEvent) + Send + Sync>;

/// Deps injected into the flow nodes (constructor injection, not params).
pub struct FlowDeps {
    /// Hot-swappable (the /models command rebuilds the client at runtime; the
    /// Decide node reads it at call time).
    pub llm: Arc<RwLock<Arc<dyn LlmClient>>>,
    pub specs: Vec<ToolSpec>,
    /// Ordered tool set (order preserved for the "Available:" listing).
    pub tools: Vec<ToolDef>,
    pub cwd: String,
    /// Event sink (renderer).
    pub emit: EmitFn,
    /// Optional per-tool approval. When set, each call is confirmed first.
    pub confirm: Option<ConfirmFn>,
    /// Hard cap on tool rounds per turn (Flow max_steps is a separate safety net).
    pub max_tool_rounds: usize,
    /// Live output sink (e.g. bash) — forwarded into tool ToolContext.stream.
    pub stream: Option<Arc<dyn Fn(&str) + Send + Sync>>,
    /// Whether the active model emits reasoning/thoughts. When false, thinking
    /// deltas are dropped rather than emitted to the renderer.
    pub reasoning: Arc<AtomicBool>,
    /// Optional cheaper client for sub-agents (`task` / `parallel_tasks`), from
    /// `FOCKETCODE_SUBAGENT_MODEL`. None ⇒ sub-agents use the parent's client.
    pub sub_llm: Option<Arc<RwLock<Arc<dyn LlmClient>>>>,
    /// Mid-turn user input: lines the user typed while the agent was working.
    /// Drained by Decide before each model call (injected as user messages), so
    /// new guidance reaches the model at the next opportunity. None ⇒ no
    /// injection (sub-agents never take the parent's queue).
    pub injections: Option<crate::keys::InjectionQueue>,
    /// Spawn an isolated sub-agent (the `task` tool). Bounds recursion. The
    /// calling tool passes its own cancellation token so ESC aborts the
    /// sub-agent cooperatively too.
    pub spawn_sub_agent: Option<
        Arc<
            dyn Fn(String, SubAgentType, Option<CancellationToken>) -> BoxFuture<'static, String>
                + Send
                + Sync,
        >,
    >,
    /// Spawn N sub-agents concurrently (the `parallel_tasks` tool).
    pub spawn_parallel_sub_agents: Option<
        Arc<
            dyn Fn(Vec<String>, Option<usize>, Option<CancellationToken>) -> BoxFuture<'static, Vec<String>>
                + Send
                + Sync,
        >,
    >,
}

impl FlowDeps {
    pub fn tool(&self, name: &str) -> Option<&ToolDef> {
        self.tools.iter().find(|t| t.name == name)
    }
    pub fn tool_names(&self) -> Vec<&str> {
        self.tools.iter().map(|t| t.name.as_str()).collect()
    }
}

/// One tool-call outcome, collected by RunTools and folded into the transcript.
#[derive(Clone, Debug)]
struct ToolOutcome {
    id: String,
    name: String,
    content: String,
    is_error: bool,
}

fn shared_to_agent(shared: &Shared) -> Result<AgentShared> {
    serde_json::from_value(shared.clone())
        .map_err(|e| FlowError::msg(format!("corrupt agent shared: {e}")))
}

fn agent_to_shared(agent: &AgentShared) -> Result<Shared> {
    serde_json::to_value(agent).map_err(|e| FlowError::msg(format!("agent shared: {e}")))
}

/* ------------------------------- Decide --------------------------------- */

#[derive(Clone)]
struct Decide {
    core: NodeCore,
    deps: Arc<FlowDeps>,
}

#[async_trait::async_trait]
impl FlowNode for Decide {
    impl_node_core!(core);

    async fn prep(&self, shared: &mut Shared) -> Result<Value> {
        // Mid-turn injection: anything the user typed while the agent worked
        // joins the transcript as fresh user messages BEFORE the model call,
        // so the model sees new guidance at the next opportunity.
        if let Some(queue) = &self.deps.injections {
            let queued: Vec<String> = std::mem::take(&mut *queue.lock().unwrap());
            if !queued.is_empty() {
                let mut agent = shared_to_agent(shared)?;
                for text in queued {
                    agent.messages.push(Message::user_text(text));
                }
                *shared = agent_to_shared(&agent)?;
            }
        }
        Ok(shared.clone())
    }

    async fn exec(&self, prep_res: &Value) -> Result<Value> {
        let agent = shared_to_agent(prep_res)?;
        // Tool-round budget: stop the model from looping past the cap.
        if agent.tool_rounds >= self.deps.max_tool_rounds {
            let text = "(tool budget reached — stopping the loop)";
            let turn = AssistantTurn {
                content: vec![ContentBlock::Text { text: text.into() }],
                stop_reason: "end_turn".into(),
                usage: None,
            };
            return serde_json::to_value(turn).map_err(|e| FlowError::msg(e.to_string()));
        }
        let llm = self.deps.llm.read().unwrap().clone();
        // Shape the wire view: thinking stripped, stale/duplicate tool results
        // elided. The stored transcript keeps the full content.
        let req = CompleteRequest {
            system: agent.system,
            messages: crate::request_prep::prepare_request_messages_auto(&agent.messages),
            tools: self.deps.specs.clone(),
            max_tokens: None,
            signal: self.core.signal(),
        };
        let emit = self.deps.emit.clone();
        let flush_emit = self.deps.emit.clone();
        let reasoning = self.deps.reasoning.load(Ordering::Relaxed);
        // Set once anything (text, thinking, tool start) has streamed: a retry
        // past that point would double-print output and double-tap tokens, so
        // transient retries below only fire on a clean pre-stream failure.
        let streamed = Arc::new(AtomicBool::new(false));
        let streamed_flag = streamed.clone();
        // Strip the completion marker from the LIVE stream (it stays in the
        // stored turn for the harness's continuation check). Held across deltas
        // so a marker split over chunks never flashes.
        let stripper = Arc::new(std::sync::Mutex::new(
            crate::continuation::MarkerStripper::new(),
        ));
        let on_delta = {
            let stripper = stripper.clone();
            move |d: StreamDelta| {
                streamed_flag.store(true, Ordering::Relaxed);
                match d {
                    StreamDelta::Text { text } => {
                        let shown = stripper.lock().unwrap().push(&text);
                        if !shown.is_empty() {
                            emit(FlowEvent::Text { text: shown });
                        }
                    }
                    // Forward thoughts only when the active model is known to reason.
                    StreamDelta::Thinking { text } if reasoning => {
                        emit(FlowEvent::Thinking { text })
                    }
                    _ => {}
                }
            }
        };
        // Bounded retry on transient provider failures (rate limits, overload,
        // 5xx, transport). Context-overflow errors are NOT retried here — the
        // harness trims the transcript and re-runs the whole turn once.
        const MAX_ATTEMPTS: usize = 3; // initial try + 2 retries
        let mut attempt = 0usize;
        let turn = loop {
            match llm.complete(&req, &on_delta).await {
                Ok(turn) => break turn,
                Err(e) => {
                    attempt += 1;
                    let retryable = crate::recovery::classify_llm_error(&e.to_string())
                        == crate::recovery::LlmErrorKind::Transient
                        && !streamed.load(Ordering::Relaxed)
                        && attempt < MAX_ATTEMPTS;
                    if !retryable {
                        return Err(FlowError::msg(e.to_string()));
                    }
                    // The flow's abort race wraps this exec, so ESC still
                    // interrupts the backoff sleep.
                    tokio::time::sleep(std::time::Duration::from_millis(
                        500 * attempt as u64,
                    ))
                    .await;
                }
            }
        };
        // Emit any text the stripper held back waiting to see if it was the
        // marker (with a trailing marker removed).
        let tail = stripper.lock().unwrap().finish();
        if !tail.is_empty() {
            flush_emit(FlowEvent::Text { text: tail });
        }
        serde_json::to_value(turn).map_err(|e| FlowError::msg(e.to_string()))
    }

    async fn post(
        &self,
        shared: &mut Shared,
        _prep_res: &Value,
        exec_res: &Value,
    ) -> Result<focket_rs::Action> {
        let mut agent = shared_to_agent(shared)?;
        let turn: AssistantTurn = serde_json::from_value(exec_res.clone())
            .map_err(|e| FlowError::msg(format!("assistant turn: {e}")))?;

        agent
            .messages
            .push(Message::assistant(turn.content.clone()));
        agent.last_turn = Some(turn.clone());
        // Accumulate cumulative totals (for cost); record the current context
        // occupancy as the LAST request's prompt size (input + cached, which
        // all count toward the window) — NOT a running sum.
        if let Some(u) = &turn.usage {
            agent.usage.input_tokens += u.input_tokens;
            agent.usage.output_tokens += u.output_tokens;
            let prompt = u.input_tokens
                + u.cache_read_input_tokens.unwrap_or(0)
                + u.cache_creation_input_tokens.unwrap_or(0);
            if prompt > 0 {
                agent.usage.context_tokens = prompt;
            }
        }

        let tool_uses: Vec<&ContentBlock> = turn
            .content
            .iter()
            .filter(|c| matches!(c, ContentBlock::ToolUse { .. }))
            .collect();

        if !tool_uses.is_empty() && agent.tool_rounds < self.deps.max_tool_rounds {
            agent.pending = tool_uses
                .iter()
                .map(|t| match t {
                    ContentBlock::ToolUse { id, name, input } => PendingToolCall {
                        id: id.clone(),
                        name: name.clone(),
                        input: input.clone(),
                    },
                    _ => unreachable!(),
                })
                .collect();
            *shared = agent_to_shared(&agent)?;
            for t in &agent.pending {
                (self.deps.emit)(FlowEvent::ToolUse {
                    id: t.id.clone(),
                    name: t.name.clone(),
                    input: t.input.clone(),
                });
            }
            return Ok(Some("tools".to_string()));
        }
        agent.pending = vec![];
        *shared = agent_to_shared(&agent)?;
        (self.deps.emit)(FlowEvent::AssistantDone {
            stop_reason: turn.stop_reason.clone(),
        });
        Ok(None) // no edge → clean termination (default action, no warning)
    }
}

/* ------------------------------- RunTools ------------------------------- */

/// Partition a model turn's tool calls into execution groups (ported from
/// Claude Code's `partitionToolCalls`): CONSECUTIVE concurrency-safe calls
/// (read/ls/grep/task_list/task_get) merge into one parallel group; every
/// unsafe call (write/edit/bash/todo/…) becomes a singleton that runs
/// serially. Groups run in order, so a write never races a neighbouring read.
pub fn partition_tool_calls(
    pending: &[PendingToolCall],
    deps: &FlowDeps,
) -> Vec<Vec<PendingToolCall>> {
    let safe = |tc: &PendingToolCall| deps.tool(&tc.name).is_some_and(|t| t.concurrency_safe);
    let mut groups: Vec<Vec<PendingToolCall>> = vec![];
    for tc in pending {
        let merge = match groups.last() {
            Some(last) => safe(tc) && safe(&last[0]),
            None => false,
        };
        if merge {
            groups.last_mut().unwrap().push(tc.clone());
        } else {
            groups.push(vec![tc.clone()]);
        }
    }
    groups
}

/// The shared todo state for the current run (captured in prep, written back
/// in post). The `todo` tool's side effects land here mid-exec.
type TodoSlot = Arc<Mutex<Vec<Todo>>>;

#[derive(Clone)]
struct RunTools {
    core: NodeCore,
    deps: Arc<FlowDeps>,
    cur_todos: Arc<Mutex<Option<TodoSlot>>>,
}

#[async_trait::async_trait]
impl FlowNode for RunTools {
    impl_node_core!(core);

    async fn prep(&self, shared: &mut Shared) -> Result<Value> {
        let agent = shared_to_agent(shared)?;
        *self.cur_todos.lock().unwrap() = Some(Arc::new(Mutex::new(agent.todos.clone())));
        serde_json::to_value(&agent.pending).map_err(|e| FlowError::msg(e.to_string()))
    }

    /// Run the calls: safe groups concurrently, unsafe singletons serially.
    /// Individual failures never abort the rest — each becomes an error result.
    async fn exec(&self, prep_res: &Value) -> Result<Value> {
        let pending: Vec<PendingToolCall> = serde_json::from_value(prep_res.clone())
            .map_err(|e| FlowError::msg(format!("pending: {e}")))?;
        let groups = partition_tool_calls(&pending, &self.deps);
        let mut outcomes: Vec<Option<ToolOutcome>> = (0..pending.len()).map(|_| None).collect();
        let index_of: std::collections::HashMap<&str, usize> = pending
            .iter()
            .enumerate()
            .map(|(i, tc)| (tc.id.as_str(), i))
            .collect();
        for group in groups {
            let results: Vec<ToolOutcome> = if group.len() == 1 {
                vec![self.exec_item(&group[0]).await]
            } else {
                futures_util::future::join_all(group.iter().map(|tc| self.exec_item(tc))).await
            };
            for r in results {
                if let Some(i) = index_of.get(r.id.as_str()) {
                    outcomes[*i] = Some(r);
                }
            }
        }
        let outcomes: Vec<ToolOutcome> = outcomes.into_iter().flatten().collect();
        serde_json::to_value(&outcomes_json(&outcomes)).map_err(|e| FlowError::msg(e.to_string()))
    }

    async fn post(
        &self,
        shared: &mut Shared,
        _prep_res: &Value,
        exec_res: &Value,
    ) -> Result<focket_rs::Action> {
        let mut agent = shared_to_agent(shared)?;
        let outcomes = outcomes_from_json(exec_res)?;
        // Anthropic expects tool results in a single user turn, one block per call.
        agent.messages.push(Message {
            role: "user".into(),
            content: outcomes
                .iter()
                .map(|o| ContentBlock::ToolResult {
                    tool_use_id: o.id.clone(),
                    content: o.content.clone(),
                    is_error: if o.is_error { Some(true) } else { None },
                })
                .collect(),
        });
        agent.pending = vec![];
        agent.tool_rounds += 1;
        // Fold any live todo updates back into the transcript state.
        if let Some(slot) = self.cur_todos.lock().unwrap().as_ref() {
            agent.todos = slot.lock().unwrap().clone();
        }
        *shared = agent_to_shared(&agent)?;
        Ok(None) // default edge → back to Decide
    }
}

fn outcomes_json(outcomes: &[ToolOutcome]) -> Vec<Value> {
    outcomes
        .iter()
        .map(|o| {
            serde_json::json!({
                "id": o.id, "name": o.name, "content": o.content, "is_error": o.is_error,
            })
        })
        .collect()
}

fn outcomes_from_json(v: &Value) -> Result<Vec<ToolOutcome>> {
    let arr = v.as_array().cloned().unwrap_or_default();
    Ok(arr
        .iter()
        .map(|o| ToolOutcome {
            id: o
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            name: o
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            content: o
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            is_error: o.get("is_error").and_then(Value::as_bool).unwrap_or(false),
        })
        .collect())
}

impl RunTools {
    async fn exec_item(&self, tc: &PendingToolCall) -> ToolOutcome {
        let tool = self.deps.tool(&tc.name).cloned();
        (self.deps.emit)(FlowEvent::ToolStart { id: tc.id.clone() });
        let t0 = Instant::now();
        let ms = || t0.elapsed().as_millis() as u64;

        let Some(tool) = tool else {
            let result = format!(
                "Error: unknown tool \"{}\". Available: {}.",
                tc.name,
                self.deps.tool_names().join(", ")
            );
            (self.deps.emit)(FlowEvent::ToolEnd {
                id: tc.id.clone(),
                result: result.clone(),
                is_error: true,
                ms: ms(),
            });
            return ToolOutcome {
                id: tc.id.clone(),
                name: tc.name.clone(),
                content: result,
                is_error: true,
            };
        };

        // HITL seam: optional per-tool approval.
        if let Some(confirm) = &self.deps.confirm {
            if !confirm(tc.clone()).await {
                let result = "Tool call denied by user.".to_string();
                (self.deps.emit)(FlowEvent::ToolEnd {
                    id: tc.id.clone(),
                    result: result.clone(),
                    is_error: true,
                    ms: ms(),
                });
                return ToolOutcome {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    content: result,
                    is_error: true,
                };
            }
        }

        // Stateful-tool seam: the `todo` tool replaces the live task list. The
        // flow owns the slot + emit, so the mutation happens here, not in the tool.
        let todos_slot = self.cur_todos.lock().unwrap().clone();
        let emit = self.deps.emit.clone();
        let ctx = ToolContext {
            cwd: self.deps.cwd.clone(),
            signal: self.core.signal(),
            stream: self.deps.stream.clone(),
            update_todos: todos_slot.clone().map(|slot| {
                let emit = emit.clone();
                Arc::new(move |todos: Vec<Todo>| {
                    *slot.lock().unwrap() = todos.clone();
                    emit(FlowEvent::Todos { todos });
                }) as Arc<dyn Fn(Vec<Todo>) + Send + Sync>
            }),
            get_todos: todos_slot.map(|slot| {
                Arc::new(move || slot.lock().unwrap().clone())
                    as Arc<dyn Fn() -> Vec<Todo> + Send + Sync>
            }),
            spawn_sub_agent: self.deps.spawn_sub_agent.clone(),
            spawn_parallel_sub_agents: self.deps.spawn_parallel_sub_agents.clone(),
        };

        match (tool.run)(tc.input.clone(), ctx).await {
            Ok(result) => {
                (self.deps.emit)(FlowEvent::ToolEnd {
                    id: tc.id.clone(),
                    result: result.clone(),
                    is_error: false,
                    ms: ms(),
                });
                ToolOutcome {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    content: result,
                    is_error: false,
                }
            }
            Err(e) => {
                let result = format!("Error in tool {}: {e}", tc.name);
                (self.deps.emit)(FlowEvent::ToolEnd {
                    id: tc.id.clone(),
                    result: result.clone(),
                    is_error: true,
                    ms: ms(),
                });
                ToolOutcome {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    content: result,
                    is_error: true,
                }
            }
        }
    }
}

/* ------------------------------ agent flow ------------------------------ */

/// Build the agent-loop flow. The returned flow is reusable: call `run(shared)`
/// once per user turn with an evolving transcript in `shared.messages`.
///
/// `max_steps` is focket-rs's cycle guard — it caps total node visits per turn,
/// so even a model stuck calling tools forever terminates cleanly.
pub fn build_agent_flow(deps: &Arc<FlowDeps>) -> Flow {
    let decide: NodeRef = Arc::new(Decide {
        core: NodeCore::named("decide"),
        deps: deps.clone(),
    });
    let run_tools: NodeRef = Arc::new(RunTools {
        core: NodeCore::named("run_tools"),
        deps: deps.clone(),
        cur_todos: Arc::new(Mutex::new(None)),
    });

    decide.on("tools").to(run_tools.clone()); // model wants tools → run them
    run_tools.next(decide.clone()); // after running → decide again
    // "done" (or any other action) has no edge → clean termination.

    Flow::new(decide)
        .with_max_steps(deps.max_tool_rounds * 2 + 4) // each round is 2 visits, +bookkeeping
        .with_name("agent")
}

/* ----------------------------- sub-agent ------------------------------- */

/// A focused system prompt for sub-agents: they run ONE delegated task and
/// report. No need for skills/todos metadata — keep the sub-context lean.
fn sub_agent_system_prompt(cwd: &str, tools: &[ToolSpec], preset: SubAgentType) -> String {
    let tool_lines = tools
        .iter()
        .map(|t| format!("- {}: {}", t.name, t.description))
        .collect::<Vec<_>>()
        .join("\n");
    if preset == SubAgentType::Explore {
        // Read-only research agent (ported from Claude Code's explore agent).
        return [
            "You are an explore sub-agent inside focketcode — a READ-ONLY research",
            "agent. You were delegated a research question about the codebase. Search",
            "thoroughly with the read/ls/grep tools, then reply with your findings:",
            "concrete file:line references, what you found AND what you did NOT find",
            "(negative results matter). You cannot modify anything.",
            "Your full reply is returned to the parent — make it self-contained.",
            "",
            &format!("Working directory: {cwd}"),
            "",
            "## Tools",
            &tool_lines,
            "",
            "## Guidelines",
            "- Be thorough: check multiple naming conventions and locations.",
            "- Cite exact paths with line numbers for every claim.",
            "- Do exactly what was asked; don't expand scope.",
        ]
        .join("\n");
    }
    [
        "You are a focused sub-agent inside focketcode. You were delegated a single,",
        "well-scoped task. Do the work using the tools, then reply with a concise",
        "summary of what you found / did (your full reply is returned to the parent).",
        "Be precise and self-contained — the parent only sees your final text.",
        "",
        &format!("Working directory: {cwd}"),
        "",
        "## Tools",
        &tool_lines,
        "",
        "## Guidelines",
        "- Prefer specific tools (read/edit/grep/ls) over bash.",
        "- Do exactly what was asked; don't expand scope.",
        "- When done, stop calling tools and write your summary.",
    ]
    .join("\n")
}

/// Options for [`run_sub_agent`].
#[derive(Clone)]
pub struct SubAgentOptions {
    /// Cap on sub-agent tool rounds (separate from the parent's budget).
    pub max_tool_rounds: Option<usize>,
    /// Preset: "general" (full tools minus delegation) or "explore" (read-only).
    pub preset: SubAgentType,
}

impl Default for SubAgentOptions {
    fn default() -> Self {
        Self::general()
    }
}

impl SubAgentOptions {
    pub fn general() -> Self {
        SubAgentOptions {
            max_tool_rounds: None,
            preset: SubAgentType::General,
        }
    }
}

/// Spawn an isolated sub-agent that runs ONE delegated task to completion and
/// returns its final assistant text. The sub-flow runs over a FRESH
/// `AgentShared` (empty transcript + focused system prompt) so the parent's
/// context stays clean — only the summary comes back.
///
/// Recursion is bounded by construction: the sub-agent's tool set omits `task`,
/// so a sub-agent cannot spawn further sub-agents (depth ≤ 1). Sub-agent
/// progress (tool calls, results, thinking) is forwarded to the parent's
/// renderer.
/// `signal` is the caller's cancellation token (from the tool's ToolContext):
/// ESC/Ctrl+C cancels the sub-flow cooperatively instead of only relying on
/// the parent's exec future being dropped.
pub async fn run_sub_agent(
    parent_deps: &Arc<FlowDeps>,
    prompt: &str,
    opts: SubAgentOptions,
    signal: Option<CancellationToken>,
) -> Result<String> {
    let max_tool_rounds = opts
        .max_tool_rounds
        .unwrap_or_else(|| 15usize.min(parent_deps.max_tool_rounds));
    let preset = opts.preset;

    // Sub-agents get the parent's tools MINUS the delegation tools (recursion
    // guard). The "explore" preset is stricter: an ALLOWLIST of read-only tools.
    const DISALLOWED: &[&str] = &["task", "parallel_tasks"];
    const EXPLORE_ALLOW: &[&str] = &["read", "ls", "grep"];
    let keep = |name: &str| {
        !DISALLOWED.contains(&name)
            && (preset != SubAgentType::Explore || EXPLORE_ALLOW.contains(&name))
    };
    let sub_tools: Vec<ToolDef> = parent_deps
        .tools
        .iter()
        .filter(|t| keep(&t.name))
        .cloned()
        .collect();
    let sub_specs: Vec<ToolSpec> = parent_deps
        .specs
        .iter()
        .filter(|s| keep(&s.name) && !DISALLOWED.contains(&s.name.as_str()))
        .cloned()
        .collect();

    // A fresh, isolated shared: empty transcript, lean focused prompt.
    let mut agent = AgentShared::new(sub_agent_system_prompt(
        &parent_deps.cwd,
        &sub_specs,
        preset,
    ));
    agent.messages.push(Message::user_text(prompt));

    let sub_deps = Arc::new(FlowDeps {
        llm: parent_deps
            .sub_llm
            .clone()
            .unwrap_or_else(|| parent_deps.llm.clone()),
        sub_llm: None, // sub-agents cannot spawn further sub-agents anyway
        injections: None, // sub-agents never see the parent's mid-turn input
        specs: sub_specs,
        tools: sub_tools,
        cwd: parent_deps.cwd.clone(),
        emit: parent_deps.emit.clone(),
        confirm: parent_deps.confirm.clone(),
        max_tool_rounds,
        stream: parent_deps.stream.clone(),
        reasoning: parent_deps.reasoning.clone(),
        // Sub-agents must NOT spawn further sub-agents or swarms.
        spawn_sub_agent: None,
        spawn_parallel_sub_agents: None,
    });

    let mut shared = agent_to_shared(&agent)?;
    build_agent_flow(&sub_deps).run(&mut shared, signal).await?;
    let agent = shared_to_agent(&shared)?;

    // Extract the sub-agent's final assistant text as the summary.
    let last = agent.messages.iter().rev().find(|m| m.role == "assistant");
    let text = last
        .map(|m| {
            m.content
                .iter()
                .filter_map(ContentBlock::as_text)
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default()
        .trim()
        .to_string();
    Ok(if text.is_empty() {
        "(sub-agent produced no summary)".to_string()
    } else {
        text
    })
}

/* --------------------------- parallel swarm ---------------------------- */

/// A single sub-agent as a ForkJoin branch. Runs one delegated task over an
/// isolated context, BUFFERING its inner events (so concurrent sub-agents don't
/// garble the single output sink), then flushes them sequentially once
/// complete. Never throws — failures become an error summary.
#[derive(Clone)]
struct SubAgentBranch {
    core: NodeCore,
    deps: Arc<FlowDeps>,
    prompt: String,
    label: String,
    buffer: Arc<Mutex<Vec<FlowEvent>>>,
    flush_lock: Arc<tokio::sync::Mutex<()>>,
}

#[async_trait::async_trait]
impl FlowNode for SubAgentBranch {
    impl_node_core!(core);

    async fn exec(&self, _prep_res: &Value) -> Result<Value> {
        // The sub-agent emits into THIS branch's buffer (isolated), not the
        // parent sink — concurrency-safe. Flushed in order after completion.
        let buffer = self.buffer.clone();
        let branch_deps = Arc::new(FlowDeps {
            llm: self.deps.llm.clone(),
            sub_llm: self.deps.sub_llm.clone(),
            specs: self.deps.specs.clone(),
            tools: self.deps.tools.clone(),
            cwd: self.deps.cwd.clone(),
            emit: Arc::new(move |e| buffer.lock().unwrap().push(e)),
            confirm: self.deps.confirm.clone(),
            max_tool_rounds: self.deps.max_tool_rounds,
            stream: self.deps.stream.clone(),
            reasoning: self.deps.reasoning.clone(),
            injections: None, // swarm branches stay isolated too
            spawn_sub_agent: self.deps.spawn_sub_agent.clone(),
            spawn_parallel_sub_agents: self.deps.spawn_parallel_sub_agents.clone(),
        });
        let (summary, on_error) =
            match run_sub_agent(
                &branch_deps,
                &self.prompt,
                SubAgentOptions::general(),
                // The branch's linked child token (from the ForkJoin's signal):
                // cancelling the turn cancels every in-flight sub-agent.
                self.core.signal(),
            )
            .await
            {
                Ok(s) => (s, None),
                Err(e) => {
                    let msg = e.to_string();
                    (format!("Error in sub-agent: {msg}"), Some(msg))
                }
            };
        // Serialize flushes so concurrent branches' buffered events don't
        // interleave. Branches flush ASAP on completion.
        {
            let _guard = self.flush_lock.lock().await;
            (self.deps.emit)(FlowEvent::TaskStart {
                id: self.label.clone(),
                prompt: self.prompt.clone(),
            });
            for e in self.buffer.lock().unwrap().iter() {
                (self.deps.emit)(e.clone());
            }
            let result = match &on_error {
                Some(msg) => format!("Error: {msg}"),
                None => format!("{} events", self.buffer.lock().unwrap().len()),
            };
            (self.deps.emit)(FlowEvent::TaskEnd {
                id: self.label.clone(),
                result,
                is_error: on_error.is_some(),
                ms: 0,
            });
        }
        Ok(Value::String(summary))
    }

    async fn post(
        &self,
        shared: &mut Shared,
        _prep_res: &Value,
        exec_res: &Value,
    ) -> Result<focket_rs::Action> {
        shared["summary"] = exec_res.clone();
        Ok(None)
    }
}

/// Options for [`run_parallel_sub_agents`].
#[derive(Clone, Default)]
pub struct ParallelSwarmOptions {
    /// Max sub-agents running at once (API rate-limit friendly). Default 4.
    pub concurrency: Option<usize>,
    /// Per-sub-agent tool-round cap. Default: min(15, parent budget).
    pub max_tool_rounds: Option<usize>,
}

/// Join op: collect each branch's `summary` into the results vec (in order).
#[derive(Clone)]
struct SwarmOps {
    results: Arc<Mutex<Vec<String>>>,
}

#[async_trait::async_trait]
impl ForkJoinOps for SwarmOps {
    async fn join(&self, _shared: &mut Shared, branch_shareds: &[Option<Shared>]) -> Result<()> {
        let mut results = self.results.lock().unwrap();
        for (i, bs) in branch_shareds.iter().enumerate() {
            let summary = bs
                .as_ref()
                .and_then(|s| s.get("summary"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("(sub-agent {i} produced no summary)"));
            if i < results.len() {
                results[i] = summary;
            }
        }
        Ok(())
    }
}

/// Spawn N sub-agents concurrently over isolated contexts, return one summary
/// per task (in order). Built on focket-rs's `ForkJoin`: each task is a
/// distinct `SubAgentBranch` node running over its own cloned shared, bounded
/// by `concurrency`, with `fail_fast:false` so one failure doesn't abort the
/// rest.
///
/// Output serialization: branches buffer their inner events and flush them one
/// at a time (via a shared lock) as they complete — so even though sub-agents
/// run in parallel, the terminal output is clean and non-interleaved.
/// `signal` is the caller's cancellation token; the ForkJoin links per-branch
/// child tokens to it, so one ESC cancels the whole swarm cooperatively.
pub async fn run_parallel_sub_agents(
    parent_deps: &Arc<FlowDeps>,
    prompts: Vec<String>,
    opts: ParallelSwarmOptions,
    signal: Option<CancellationToken>,
) -> Result<Vec<String>> {
    if prompts.is_empty() {
        return Ok(vec![]);
    }
    let concurrency = opts.concurrency.unwrap_or(4).max(1);

    let flush_lock = Arc::new(tokio::sync::Mutex::new(()));
    let branches: Vec<NodeRef> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            Arc::new(SubAgentBranch {
                core: NodeCore::named(format!("swarm_branch_{i}")),
                deps: parent_deps.clone(),
                prompt: p.clone(),
                label: format!("sub_{i}"),
                buffer: Arc::new(Mutex::new(vec![])),
                flush_lock: flush_lock.clone(),
            }) as NodeRef
        })
        .collect();

    let results = Arc::new(Mutex::new(vec![String::new(); prompts.len()]));
    let fj = ForkJoin::with_ops(
        branches,
        SwarmOps {
            results: results.clone(),
        },
    )
    .with_concurrency(concurrency)
    .with_fail_fast(false)
    .with_node_opts(focket_rs::NodeOpts::new().name("swarm"));

    (parent_deps.emit)(FlowEvent::SwarmStart {
        count: prompts.len(),
        prompts: prompts.clone(),
    });
    let t0 = Instant::now();
    let fj_ref: NodeRef = Arc::new(fj);
    let mut shared = serde_json::json!({});
    fj_ref.run(&mut shared, signal).await?;
    (parent_deps.emit)(FlowEvent::SwarmEnd {
        count: prompts.len(),
        ms: t0.elapsed().as_millis() as u64,
    });
    Ok(std::mem::take(&mut *results.lock().unwrap()))
}
