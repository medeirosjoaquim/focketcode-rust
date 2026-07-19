//! Shared test helpers: a scripted LLM client + flow wiring.
#![allow(dead_code)]

use focketcode_rs::flow::{FlowDeps, build_agent_flow};
use focketcode_rs::harness::{build_system_prompt, to_specs};
use focketcode_rs::llm::LlmError;
use focketcode_rs::tools::default_tools;
use focketcode_rs::types::{
    AgentShared, AssistantTurn, CompleteRequest, ContentBlock, LlmClient, Message, StreamDelta,
};
use serde_json::{Value, json};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, RwLock};

/// A client that replays a queue of scripted assistant turns.
pub struct ScriptedClient {
    script: Vec<AssistantTurn>,
    i: Mutex<usize>,
}

impl ScriptedClient {
    pub fn new(script: Vec<AssistantTurn>) -> Self {
        ScriptedClient {
            script,
            i: Mutex::new(0),
        }
    }
}

#[async_trait::async_trait]
impl LlmClient for ScriptedClient {
    fn name(&self) -> &str {
        "scripted"
    }

    async fn complete(
        &self,
        _req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        let mut i = self.i.lock().unwrap();
        let turn = self
            .script
            .get(*i)
            .cloned()
            .unwrap_or_else(|| AssistantTurn {
                content: vec![ContentBlock::Text {
                    text: "(script exhausted)".into(),
                }],
                stop_reason: "end_turn".into(),
                usage: None,
            });
        *i += 1;
        drop(i);
        for b in &turn.content {
            match b {
                ContentBlock::Text { text } => on_delta(StreamDelta::Text { text: text.clone() }),
                ContentBlock::ToolUse { id, name, input } => {
                    on_delta(StreamDelta::ToolUseStart {
                        id: id.clone(),
                        name: name.clone(),
                    });
                    on_delta(StreamDelta::ToolInputDelta {
                        id: id.clone(),
                        partial_json: serde_json::to_string(input).unwrap_or_default(),
                    });
                }
                _ => {}
            }
        }
        on_delta(StreamDelta::Done {
            stop_reason: turn.stop_reason.clone(),
        });
        Ok(turn)
    }
}

pub fn tool_use(id: &str, name: &str, input: Value) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.into(),
        name: name.into(),
        input,
    }
}

pub fn text(t: &str) -> ContentBlock {
    ContentBlock::Text { text: t.into() }
}

pub fn tool_turn(id: &str, name: &str, input: Value) -> AssistantTurn {
    AssistantTurn {
        content: vec![tool_use(id, name, input)],
        stop_reason: "tool_use".into(),
        usage: None,
    }
}

pub fn text_turn(t: &str) -> AssistantTurn {
    AssistantTurn {
        content: vec![text(t)],
        stop_reason: "end_turn".into(),
        usage: None,
    }
}

/// Wire up FlowDeps with the default tools over `cwd` (max_tool_rounds = 10).
pub fn deps_for(cwd: &str, script: Vec<AssistantTurn>) -> (Arc<FlowDeps>, AgentShared) {
    deps_for_extra(cwd, script, 10, None)
}

/// Wire up FlowDeps over an arbitrary client (failure injection etc.).
pub fn deps_with_client(cwd: &str, client: Arc<dyn LlmClient>) -> (Arc<FlowDeps>, AgentShared) {
    let tools = default_tools();
    let mut agent = AgentShared::new(build_system_prompt(cwd, &tools, &[]));
    agent.messages.push(Message::user_text("do the task"));
    let deps = Arc::new(FlowDeps {
        llm: Arc::new(RwLock::new(client)),
        specs: to_specs(&tools),
        tools,
        cwd: cwd.to_string(),
        emit: Arc::new(|_| {}),
        confirm: None,
        max_tool_rounds: 10,
        stream: None,
        reasoning: Arc::new(AtomicBool::new(false)),
        sub_llm: None,
        injections: None,
        spawn_sub_agent: None,
        spawn_parallel_sub_agents: None,
    });
    (deps, agent)
}

pub fn deps_for_extra(
    cwd: &str,
    script: Vec<AssistantTurn>,
    max_tool_rounds: usize,
    confirm: Option<focketcode_rs::flow::ConfirmFn>,
) -> (Arc<FlowDeps>, AgentShared) {
    let tools = default_tools();
    let mut agent = AgentShared::new(build_system_prompt(cwd, &tools, &[]));
    agent.messages.push(Message::user_text("do the task"));
    let deps = Arc::new(FlowDeps {
        llm: Arc::new(RwLock::new(Arc::new(ScriptedClient::new(script)))),
        specs: to_specs(&tools),
        tools,
        cwd: cwd.to_string(),
        emit: Arc::new(|_| {}),
        confirm,
        max_tool_rounds,
        stream: None,
        reasoning: Arc::new(AtomicBool::new(false)),
        sub_llm: None,
        injections: None,
        spawn_sub_agent: None,
        spawn_parallel_sub_agents: None,
    });
    (deps, agent)
}

/// Run the agent flow to completion over the given shared state.
pub async fn run_flow(deps: &Arc<FlowDeps>, agent: &AgentShared) -> AgentShared {
    let mut shared = serde_json::to_value(agent).unwrap();
    build_agent_flow(deps).run(&mut shared, None).await.unwrap();
    serde_json::from_value(shared).unwrap()
}

/// The content string of the first block of the last user message (the
/// canonical tool-result probe).
pub fn last_tool_result(agent: &AgentShared) -> String {
    let msg = agent
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .expect("a user message");
    match msg.content.first() {
        Some(ContentBlock::ToolResult { content, .. }) => content.clone(),
        other => panic!("expected tool_result, got {other:?}"),
    }
}

pub fn empty_json() -> Value {
    json!({})
}
