//! The harness: wires the LLM client, tools, system prompt, and focket-rs flow
//! into a single object you drive one user turn at a time. The LLM client lives
//! on the shared `deps` object behind a lock, so `/models` can swap
//! providers/models at runtime without rebuilding the flow (the Decide node
//! reads `deps.llm` at call time).

use crate::flow::{
    ConfirmFn, EmitFn, FlowDeps, FlowEvent, ParallelSwarmOptions, SubAgentOptions,
    build_agent_flow, run_parallel_sub_agents, run_sub_agent,
};
use crate::keys::{InjectionQueue, new_injection_queue};
use crate::llm::{LlmError, create_client, random_base36};
use crate::providers::{find_model, get_provider};
use crate::skills::{Skill, format_skill_listing, load_skills};
use crate::types::{
    AgentShared, ContentBlock, HarnessOptions, Message, SubAgentType, Todo, ToolDef, ToolSpec,
    Usage,
};
use crate::version::VERSION;
use focket_rs::{CancellationToken, Flow, FlowError};
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::Instant;

/* ------------------------------- errors --------------------------------- */

#[derive(Debug)]
pub enum HarnessError {
    UnknownProviderRegistry(String),
    NoModels(String),
    ModelNotFound(String, String),
    Llm(LlmError),
    Flow(FlowError),
    Serde(String),
}

impl fmt::Display for HarnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HarnessError::UnknownProviderRegistry(id) => write!(
                f,
                "Unknown provider \"{id}\". Available: see /models. \
                 Built-in: fake, anthropic, zai-coding, kimi-coding, minimax."
            ),
            HarnessError::NoModels(id) => write!(f, "Provider \"{id}\" has no models."),
            HarnessError::ModelNotFound(model, provider) => {
                write!(f, "Model \"{model}\" not found on provider \"{provider}\".")
            }
            HarnessError::Llm(e) => write!(f, "{e}"),
            HarnessError::Flow(e) => write!(f, "{e}"),
            HarnessError::Serde(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for HarnessError {}

/* --------------------------- system prompt ------------------------------ */

pub fn build_system_prompt(cwd: &str, tools: &[ToolDef], skills: &[Skill]) -> String {
    let tool_lines = tools
        .iter()
        .map(|t| format!("- {}: {}", t.name, t.description))
        .collect::<Vec<_>>()
        .join("\n");
    let date = chrono::Utc::now().format("%Y-%m-%d").to_string();
    [
        "You are focketcode, an expert coding agent operating in a terminal.",
        "You help the user by reading files, running commands, and editing code,",
        "iterating until the task is done.",
        "",
        &format!("Working directory: {cwd}"),
        &format!("Current date: {date}"),
        "",
        "## Tools",
        "You have these tools. Call them with well-formed JSON arguments:",
        &tool_lines,
        &format_skill_listing(skills),
        "",
        "## Guidelines",
        "- Prefer the most specific tool (read/edit/grep/ls) over bash when possible.",
        "- Keep tool output concise; don't dump huge files. Use `grep` or `read` with",
        "  offset/limit to inspect specific parts rather than reading whole large files.",
        "- When editing, use exact `oldText`→`newText` replacements; verify before writing.",
        "- `read` reports the file's content hash (#XXXX). Pass it to `edit` as `hash`",
        "  to refuse edits on a file that changed since you read it; `edit` returns",
        "  the new hash so follow-up edits can chain without re-reading.",
        "- After making changes, run relevant checks (tests/build) with bash.",
        "- For multi-step tasks (3+ steps), call the `todo` tool first to lay out a plan,",
        "  then keep statuses current as you work (one in_progress at a time).",
        "- For LONGER-LIVED work (spans sessions, has ordering constraints), use the",
        "  persistent task tools: task_create / task_update / task_list / task_get.",
        "  They store tasks on disk per project and enforce blocks/blockedBy.",
        "- For exploration-heavy sub-tasks (read many files, deep search) that would bloat",
        "  the context, delegate to a sub-agent via the `task` tool and use its summary.",
        "  Use subagent_type \"explore\" for read-only research sweeps.",
        "- For 3+ INDEPENDENT research/review tasks, run them concurrently via",
        "  `parallel_tasks` (much faster than sequential `task` calls). Never share files.",
        "- Be concise. Explain what you did, not what you're about to do.",
        "",
        "## Finishing the task",
        "- Deliver the user's request IN FULL. Keep working until every part is",
        "  implemented, wired together, and verified — do not hand back a partial result.",
        "- NEVER end your turn having only DESCRIBED a step. If you say you will do",
        "  something (\"Now I'll write main.js\"), you MUST call the tool to do it in the",
        "  SAME turn. A described-but-unexecuted step is a bug, not a stopping point.",
        "- Don't stop to report progress or ask permission for the obvious next step;",
        "  just take it. Only stop early if you are genuinely BLOCKED and need input —",
        "  and then say exactly what you need.",
        "- Before finishing, re-read the user's request and confirm nothing is missing",
        "  (entry points, wiring, and a working end-to-end result).",
        "- When — and ONLY when — the ENTIRE task is complete and verified, end your",
        "  final message with `<<TASK_COMPLETE>>` on its own line. As long as any work",
        "  remains, keep going and do NOT emit that marker. (For a plain question with",
        "  no work to do, just answer normally; the marker is not needed.)",
    ]
    .join("\n")
}

pub fn to_specs(tools: &[ToolDef]) -> Vec<ToolSpec> {
    tools
        .iter()
        .map(|t| ToolSpec {
            name: t.name.clone(),
            description: t.description.clone(),
            input_schema: t.input_schema.clone(),
        })
        .collect()
}

/* ------------------------------- session -------------------------------- */

fn legacy_session_dir() -> PathBuf {
    if let Ok(d) = std::env::var("FOCKETCODE_SESSION_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".focketcode")
        .join("sessions")
}

/// A stable per-directory session id: `last-<short hash of cwd>` so sessions
/// never collide across projects (--continue resumes THIS project's last run).
pub fn last_session_id(cwd: &str) -> String {
    format!("last-{:x}", crate::tasks::fnv1a32_utf16(cwd))
}

/// Legacy single-blob session save (kept for library compatibility).
pub fn save_session(name: &str, messages: &[Message]) -> PathBuf {
    let dir = legacy_session_dir();
    let _ = std::fs::create_dir_all(&dir);
    let file = dir.join(format!("{name}.json"));
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let json = serde_json::json!({ "name": name, "savedAt": now, "messages": messages });
    let _ = std::fs::write(
        &file,
        serde_json::to_string_pretty(&json).unwrap_or_default(),
    );
    file
}

/// Legacy single-blob session load (migration path into JSONL).
pub fn load_session(name: &str) -> Option<Vec<Message>> {
    let file = legacy_session_dir().join(format!("{name}.json"));
    let raw = std::fs::read_to_string(&file).ok()?;
    let data: serde_json::Value = serde_json::from_str(&raw).ok()?;
    serde_json::from_value(data.get("messages")?.clone()).ok()
}

/* ------------------------------- harness -------------------------------- */

/// Mutable refs so per-turn renderers/approvers can be swapped without rebuilds.
struct Refs {
    emit: EmitFn,
    confirm: Option<ConfirmFn>,
}

#[derive(Clone, Debug)]
pub struct ActiveModel {
    pub provider: String,
    pub model: String,
}

pub struct Harness {
    pub tools: Vec<ToolDef>,
    pub cwd: String,
    flow: Flow,
    shared: AgentShared,
    refs: Arc<Mutex<Refs>>,
    deps: Arc<FlowDeps>,
    active: ActiveModel,
    /// Skills discovered at startup (user + project). Listed in the system prompt.
    pub skills: Vec<Skill>,
    /// Transcript length at the last `mark_persisted` — drives delta appends.
    persisted_count: usize,
    /// Cancellation token for the in-flight turn. The CLI's Ctrl+C watcher
    /// takes and cancels it; `None` between turns.
    interrupt: Arc<Mutex<Option<CancellationToken>>>,
    /// Lines the user typed mid-turn, injected at the next model call.
    injections: InjectionQueue,
}

impl Harness {
    pub fn new(opts: HarnessOptions) -> Result<Harness, HarnessError> {
        let tools = opts.tools.unwrap_or_else(crate::tools::default_tools);
        let cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".to_string());

        let provider = get_provider(&opts.provider)
            .ok_or_else(|| HarnessError::UnknownProviderRegistry(opts.provider.clone()))?;
        let model = match opts.model {
            Some(m) => m,
            None => provider
                .models
                .first()
                .map(|m| m.id.clone())
                .ok_or_else(|| HarnessError::NoModels(opts.provider.clone()))?,
        };

        // Discover skills once at startup (user ~/.focketcode/skills + project
        // .focketcode/skills ancestors). Listed in the system prompt.
        let skills = load_skills(&cwd);
        let shared = AgentShared::new(build_system_prompt(&cwd, &tools, &skills));
        let refs = Arc::new(Mutex::new(Refs {
            emit: Arc::new(|_| {}),
            confirm: None,
        }));

        let client = match opts.client_override {
            Some(c) => c,
            None => create_client(provider.id, &model, None).map_err(HarnessError::Llm)?,
        };
        let reasoning = Arc::new(AtomicBool::new(reasoning_for(provider.id, &model)));

        // Optional cheaper model for sub-agents: FOCKETCODE_SUBAGENT_MODEL as
        // "provider:model" (or bare "model" on the current provider). Sub-agents
        // start with fresh context, so they get no benefit from the parent's
        // prompt cache anyway — routing them to a cheap model is pure savings.
        // Invalid values fall back to the parent's client (with a warning).
        let sub_llm = std::env::var("FOCKETCODE_SUBAGENT_MODEL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .and_then(|v| {
                let (sub_provider, sub_model) = match v.split_once(':') {
                    Some((p, m)) => (p.trim().to_string(), m.trim().to_string()),
                    None => (provider.id.to_string(), v.trim().to_string()),
                };
                match create_client(&sub_provider, &sub_model, None) {
                    Ok(c) => Some(Arc::new(RwLock::new(c))),
                    Err(e) => {
                        eprintln!("warning: FOCKETCODE_SUBAGENT_MODEL={v:?} unusable ({e}); sub-agents will use the main model");
                        None
                    }
                }
            });

        // The mid-turn input queue: the CLI's key watcher pushes lines here;
        // Decide drains it before each model call.
        let injections = new_injection_queue();

        // The deps object is shared with the flow nodes; `llm` is read at call
        // time, so reassigning it (set_model) hot-swaps the provider/model.
        let deps = Arc::new_cyclic(|weak: &Weak<FlowDeps>| {
            let emit_refs = refs.clone();
            let confirm_refs = refs.clone();
            // `task` tool → isolated sub-agent over a fresh transcript. Reads
            // deps lazily (via Weak) so a /models swap applies to sub-agents.
            let spawn_sub_agent = {
                let weak = weak.clone();
                let refs = refs.clone();
                Arc::new(
                    move |prompt: String,
                          ty: SubAgentType,
                          signal: Option<CancellationToken>|
                          -> crate::types::BoxFuture<'static, String> {
                        let weak = weak.clone();
                        let refs = refs.clone();
                        Box::pin(async move {
                            let Some(d) = weak.upgrade() else {
                                return "Error in sub-agent: harness gone".to_string();
                            };
                            let id = format!("task_{}", random_base36(6));
                            let t0 = Instant::now();
                            let emit = { refs.lock().unwrap().emit.clone() };
                            emit(FlowEvent::TaskStart {
                                id: id.clone(),
                                prompt: prompt.clone(),
                            });
                            match run_sub_agent(
                                &d,
                                &prompt,
                                SubAgentOptions {
                                    max_tool_rounds: None,
                                    preset: ty,
                                },
                                signal,
                            )
                            .await
                            {
                                Ok(summary) => {
                                    let ms = t0.elapsed().as_millis() as u64;
                                    emit(FlowEvent::TaskEnd {
                                        id,
                                        result: summary.clone(),
                                        is_error: false,
                                        ms,
                                    });
                                    format!("── sub-agent ({ms}ms) ──\n{summary}")
                                }
                                Err(e) => {
                                    let msg = e.to_string();
                                    let ms = t0.elapsed().as_millis() as u64;
                                    emit(FlowEvent::TaskEnd {
                                        id,
                                        result: msg.clone(),
                                        is_error: true,
                                        ms,
                                    });
                                    format!("Error in sub-agent: {msg}")
                                }
                            }
                        })
                    },
                )
                    as Arc<
                        dyn Fn(
                                String,
                                SubAgentType,
                                Option<CancellationToken>,
                            ) -> crate::types::BoxFuture<'static, String>
                            + Send
                            + Sync,
                    >
            };
            // `parallel_tasks` tool → N concurrent sub-agents via focket-rs ForkJoin.
            let spawn_parallel = {
                let weak = weak.clone();
                Arc::new(
                    move |prompts: Vec<String>,
                          concurrency: Option<usize>,
                          signal: Option<CancellationToken>|
                          -> crate::types::BoxFuture<'static, Vec<String>> {
                        let weak = weak.clone();
                        Box::pin(async move {
                            let Some(d) = weak.upgrade() else {
                                return vec!["Error: harness gone".to_string()];
                            };
                            run_parallel_sub_agents(
                                &d,
                                prompts,
                                ParallelSwarmOptions {
                                    concurrency,
                                    max_tool_rounds: None,
                                },
                                signal,
                            )
                            .await
                            .unwrap_or_else(|e| vec![format!("Error in swarm: {e}")])
                        })
                    },
                )
                    as Arc<
                        dyn Fn(
                                Vec<String>,
                                Option<usize>,
                                Option<CancellationToken>,
                            )
                                -> crate::types::BoxFuture<'static, Vec<String>>
                            + Send
                            + Sync,
                    >
            };
            FlowDeps {
                llm: Arc::new(RwLock::new(client)),
                specs: to_specs(&tools),
                tools: tools.clone(),
                cwd: cwd.clone(),
                emit: Arc::new(move |e| {
                    let f = emit_refs.lock().unwrap().emit.clone();
                    f(e);
                }),
                confirm: Some(Arc::new(move |tc| {
                    let c = confirm_refs.lock().unwrap().confirm.clone();
                    Box::pin(async move {
                        match c {
                            Some(c) => c(tc).await,
                            None => true,
                        }
                    })
                })),
                max_tool_rounds: opts.max_tool_rounds,
                stream: Some(Arc::new(|c| {
                    crate::layout::output(c);
                })),
                reasoning: reasoning.clone(),
                sub_llm,
                injections: Some(injections.clone()),
                spawn_sub_agent: Some(spawn_sub_agent),
                spawn_parallel_sub_agents: Some(spawn_parallel),
            }
        });

        let flow = build_agent_flow(&deps);
        Ok(Harness {
            tools,
            cwd,
            flow,
            shared,
            refs,
            deps,
            active: ActiveModel {
                provider: opts.provider,
                model,
            },
            skills,
            persisted_count: 0,
            interrupt: Arc::new(Mutex::new(None)),
            injections,
        })
    }

    /// Handle to the in-flight turn's cancellation token. Take + cancel it to
    /// abort the current turn cooperatively (LLM stream, running tools).
    pub fn interrupt_handle(&self) -> Arc<Mutex<Option<CancellationToken>>> {
        self.interrupt.clone()
    }

    /// The mid-turn input queue. Lines pushed here are injected into the
    /// transcript (as user messages) before the next model call — or processed
    /// by the REPL as follow-up input when the turn ends first.
    pub fn injections(&self) -> InjectionQueue {
        self.injections.clone()
    }

    /// The currently active provider/model.
    pub fn get_active_model(&self) -> ActiveModel {
        self.active.clone()
    }

    /// Switch provider and/or model at runtime (the /models command). Rebuilds
    /// the client on the shared deps object; the running flow picks it up on
    /// the next Decide. Returns MissingKeyError if the provider has no key.
    pub fn set_model(&mut self, provider_id: &str, model: &str) -> Result<(), HarnessError> {
        let provider = get_provider(provider_id)
            .ok_or_else(|| HarnessError::UnknownProviderRegistry(provider_id.to_string()))?;
        if find_model(provider, model).is_none() {
            return Err(HarnessError::ModelNotFound(
                model.to_string(),
                provider_id.to_string(),
            ));
        }
        let client = create_client(provider_id, model, None).map_err(HarnessError::Llm)?;
        *self.deps.llm.write().unwrap() = client;
        self.deps
            .reasoning
            .store(reasoning_for(provider_id, model), Ordering::Relaxed);
        self.active = ActiveModel {
            provider: provider_id.to_string(),
            model: model.to_string(),
        };
        Ok(())
    }

    /// The LLM client's display name (for the REPL header).
    pub fn llm_name(&self) -> String {
        self.deps.llm.read().unwrap().name().to_string()
    }

    /// Seed the transcript (e.g. from a loaded session).
    pub fn seed(&mut self, messages: Vec<Message>) {
        self.shared.messages = messages;
    }

    pub fn messages(&self) -> &[Message] {
        &self.shared.messages
    }

    /// The current live task list (mutated by the `todo` tool).
    pub fn todos(&self) -> &[Todo] {
        &self.shared.todos
    }

    /// Cumulative session token usage (input + output).
    pub fn usage(&self) -> Usage {
        self.shared.usage.clone()
    }

    /// The active model's context window (from the provider catalog), if any.
    pub fn context_window(&self) -> Option<u64> {
        get_provider(&self.active.provider)
            .and_then(|p| find_model(p, &self.active.model))
            .and_then(|m| m.context_window)
    }

    /// Install a per-tool approval callback (the HITL seam).
    pub fn set_confirm(&mut self, confirm: Option<ConfirmFn>) {
        self.refs.lock().unwrap().confirm = confirm;
    }

    /// Mark the current transcript length as persisted.
    pub fn mark_persisted(&mut self) {
        self.persisted_count = self.shared.messages.len();
    }

    /// Messages added since the last `mark_persisted` (the unsaved delta).
    pub fn new_messages(&self) -> &[Message] {
        &self.shared.messages[self.persisted_count..]
    }

    /// Run one user turn. Appends the user message, drives the agent loop to
    /// completion, and returns the outcome (final assistant text + whether the
    /// turn was interrupted via ESC/Ctrl+C).
    ///
    /// On interruption the CONTEXT IS KEPT: every committed assistant turn and
    /// tool result stays in the transcript, and any partial streamed text is
    /// appended as a (truncated) assistant message — so the next turn resumes
    /// from exactly where the agent was stopped.
    ///
    /// On a context-overflow provider error the turn is retried ONCE after
    /// trimming the oldest turns from the stored transcript (`recovery`);
    /// the outcome then carries `recovered_from_overflow: true`.
    pub async fn prompt(
        &mut self,
        text: &str,
        emit: EmitFn,
    ) -> Result<PromptOutcome, HarnessError> {
        self.shared.messages.push(Message::user_text(text));
        self.shared.tool_rounds = 0;
        self.shared.pending = vec![];
        // Tap the event stream for streamed-but-uncommitted assistant text, so
        // an interrupted turn doesn't lose the tokens already produced.
        let tap = Arc::new(PartialTextTap::new());
        let tapped_emit: EmitFn = {
            let tap = tap.clone();
            Arc::new(move |e| {
                tap.on_event(&e);
                emit(e);
            })
        };
        self.refs.lock().unwrap().emit = tapped_emit.clone();
        // Signal turn start so the renderer can show a live indicator during the
        // (often multi-second) gap before the first token.
        tapped_emit(FlowEvent::TurnStart {
            reasoning: self.deps.reasoning.load(Ordering::Relaxed),
        });

        let mut shared_json =
            serde_json::to_value(&self.shared).map_err(|e| HarnessError::Serde(e.to_string()))?;
        // Auto-continue loop: a tool-using turn that ends WITHOUT the completion
        // marker stalled mid-task (the model narrated a step it didn't take, or
        // hit the per-turn tool budget). Reset the budget, inject a nudge, and
        // run again — bounded by MAX_CONTINUATIONS so a model that never emits
        // the marker can't loop forever. See `continuation`.
        let mut recovered_from_overflow = false;
        let mut run_result;
        let mut continuations = 0usize;
        let turn_token = loop {
            // Arm a fresh interrupt slot per attempt so ESC/Ctrl+C aborts the
            // current run (and the continuation loop).
            let turn_token = CancellationToken::new();
            *self.interrupt.lock().unwrap() = Some(turn_token.clone());
            run_result = self.flow.run(&mut shared_json, Some(turn_token.clone())).await;
            // Context-overflow recovery: the transcript no longer fits the
            // model's window. Drop the oldest turns from the STORED transcript
            // (keeping the original task + recent tail, tool pairs intact) and
            // retry once. Committed rounds survive; the model continues.
            if let Err(ref e) = run_result {
                if !turn_token.is_cancelled()
                    && crate::recovery::classify_llm_error(&e.to_string())
                        == crate::recovery::LlmErrorKind::ContextOverflow
                {
                    if let Ok(mut agent) =
                        serde_json::from_value::<AgentShared>(shared_json.clone())
                    {
                        if crate::recovery::trim_transcript_for_overflow(&mut agent.messages) {
                            if let Ok(trimmed) = serde_json::to_value(&agent) {
                                shared_json = trimmed;
                                run_result = self
                                    .flow
                                    .run(&mut shared_json, Some(turn_token.clone()))
                                    .await;
                                recovered_from_overflow = run_result.is_ok();
                            }
                        }
                    }
                }
            }
            *self.interrupt.lock().unwrap() = None;

            // Only a clean, uninterrupted completion is eligible to continue.
            if run_result.is_err() || turn_token.is_cancelled() {
                break turn_token;
            }
            let Ok(mut agent) = serde_json::from_value::<AgentShared>(shared_json.clone()) else {
                break turn_token;
            };
            let final_text = last_assistant_text_of(&agent.messages);
            let incomplete_todos = agent
                .todos
                .iter()
                .filter(|t| t.status != crate::types::TodoStatus::Completed)
                .count();
            if !crate::continuation::needs_continuation(
                agent.tool_rounds,
                self.deps.max_tool_rounds,
                incomplete_todos,
                &final_text,
                continuations,
            ) {
                break turn_token;
            }
            // Stalled mid-task: reset the tool budget for the next stretch and
            // inject the continuation nudge, then run again.
            continuations += 1;
            agent.tool_rounds = 0;
            agent
                .messages
                .push(Message::user_text(crate::continuation::CONTINUE_NUDGE));
            shared_json = match serde_json::to_value(&agent) {
                Ok(v) => v,
                Err(_) => break turn_token,
            };
        };
        // ALWAYS re-sync from the flow's shared state — even on error. Completed
        // rounds (assistant turns, tool results, injected user lines) survive an
        // abort: that's the "context so far".
        self.shared =
            serde_json::from_value(shared_json).map_err(|e| HarnessError::Serde(e.to_string()))?;
        // Strip the completion marker from the final stored assistant message so
        // it is never replayed to the model or shown on resume.
        self.strip_completion_marker();

        let interrupted = turn_token.is_cancelled()
            || matches!(&run_result, Err(e) if e.is_aborted());
        if interrupted {
            // Keep the partial streamed text (if any) as a truncated assistant
            // message, so the model sees its own cut-off output next turn.
            let partial = tap.take();
            if !partial.trim().is_empty() {
                self.shared.messages.push(Message::assistant(vec![
                    ContentBlock::Text {
                        text: partial.trim().to_string(),
                    },
                ]));
            }
            let text = self.last_assistant_text();
            tapped_emit(FlowEvent::TurnEnd {
                tool_rounds: self.shared.tool_rounds,
            });
            return Ok(PromptOutcome {
                text,
                interrupted: true,
                recovered_from_overflow,
            });
        }
        if let Err(e) = run_result {
            return Err(HarnessError::Flow(e));
        }

        let text = self.last_assistant_text();
        tapped_emit(FlowEvent::TurnEnd {
            tool_rounds: self.shared.tool_rounds,
        });
        Ok(PromptOutcome {
            text,
            interrupted: false,
            recovered_from_overflow,
        })
    }

    /// The last assistant message's joined text (trimmed), or "".
    fn last_assistant_text(&self) -> String {
        last_assistant_text_of(&self.shared.messages)
    }

    /// Remove the completion marker from the last assistant message's text
    /// blocks, so it is never replayed to the model or shown on resume.
    fn strip_completion_marker(&mut self) {
        if let Some(m) = self
            .shared
            .messages
            .iter_mut()
            .rev()
            .find(|m| m.role == "assistant")
        {
            for block in &mut m.content {
                if let ContentBlock::Text { text } = block {
                    if crate::continuation::has_marker(text) {
                        *text = crate::continuation::strip_marker(text);
                    }
                }
            }
        }
    }
}

/// The last assistant message's joined text (trimmed), or "" — a free function
/// so the continuation loop can inspect a decoded `AgentShared` before it is
/// synced back into the harness.
fn last_assistant_text_of(messages: &[Message]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "assistant")
        .map(|m| {
            m.content
                .iter()
                .filter_map(ContentBlock::as_text)
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
        .trim()
        .to_string()
}

/// The outcome of one user turn.
#[derive(Clone, Debug)]
pub struct PromptOutcome {
    /// The final assistant text (partial when interrupted).
    pub text: String,
    /// True when the turn was aborted (ESC/Ctrl+C) before the model finished.
    pub interrupted: bool,
    /// True when the turn only succeeded after a context-overflow recovery:
    /// the oldest turns were elided from the stored transcript and the turn
    /// retried once (see `recovery`).
    pub recovered_from_overflow: bool,
}

/// Captures streamed assistant text that hasn't been committed to the
/// transcript yet, so an interrupted turn can keep it. Buffers `Text` deltas;
/// cleared whenever an assistant message is committed (its text is already in
/// the transcript then) and paused inside sub-agents (their text isn't ours).
struct PartialTextTap {
    buf: Mutex<String>,
    in_sub_agent: AtomicBool,
}

impl PartialTextTap {
    fn new() -> Self {
        PartialTextTap {
            buf: Mutex::new(String::new()),
            in_sub_agent: AtomicBool::new(false),
        }
    }

    fn on_event(&self, e: &FlowEvent) {
        match e {
            FlowEvent::Text { text } => {
                if !self.in_sub_agent.load(Ordering::Relaxed) {
                    self.buf.lock().unwrap().push_str(text);
                }
            }
            // Assistant message committed in Decide.post → its text is already
            // in the transcript; reset the buffer for the next turn of the loop.
            FlowEvent::ToolUse { .. } | FlowEvent::AssistantDone { .. } => {
                self.buf.lock().unwrap().clear();
            }
            // Sub-agent output (task/swarm) streams through the same sink but
            // never belongs to the main transcript.
            FlowEvent::TaskStart { .. } | FlowEvent::SwarmStart { .. } => {
                self.in_sub_agent.store(true, Ordering::Relaxed);
                self.buf.lock().unwrap().clear();
            }
            FlowEvent::TaskEnd { .. } | FlowEvent::SwarmEnd { .. } => {
                self.in_sub_agent.store(false, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    fn take(&self) -> String {
        std::mem::take(&mut *self.buf.lock().unwrap())
    }
}

/// Whether the model is flagged as a reasoning model (registry-driven).
fn reasoning_for(provider_id: &str, model: &str) -> bool {
    get_provider(provider_id)
        .and_then(|p| find_model(p, model))
        .is_some_and(|m| m.reasoning)
}

/// focketcode version (for /status).
pub fn version() -> &'static str {
    VERSION
}
