//! Tests for ESC interruption (context kept) and mid-turn input injection:
//!   1. Lines queued mid-turn are injected into the transcript as user
//!      messages before the next model call (Decide.prep).
//!   2. Cancelling the turn token aborts the flow — and the harness keeps the
//!      partial context (committed assistant turns, tool results), so the
//!      conversation can resume on the next prompt.
//!   3. Partial streamed text is preserved as a truncated assistant message.

mod common;
use common::*;
use focketcode_rs::flow::{FlowDeps, FlowEvent, build_agent_flow};
use focketcode_rs::harness::Harness;
use focketcode_rs::llm::LlmError;
use focketcode_rs::tools::default_tools;
use focketcode_rs::types::{
    AgentShared, AssistantTurn, CompleteRequest, ContentBlock, HarnessOptions, LlmClient, Message,
    StreamDelta, ToolDef,
};
use serde_json::{Value, json};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, RwLock};

/* ----------------------- capturing scripted client ----------------------- */

/// Replays scripted turns and captures each request's messages.
struct CapturingClient {
    script: Vec<AssistantTurn>,
    i: Mutex<usize>,
    requests: Arc<Mutex<Vec<Vec<Message>>>>,
}

#[async_trait::async_trait]
impl LlmClient for CapturingClient {
    fn name(&self) -> &str {
        "capturing"
    }
    async fn complete(
        &self,
        req: &CompleteRequest,
        _on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        self.requests.lock().unwrap().push(req.messages.clone());
        let mut i = self.i.lock().unwrap();
        let turn = self.script.get(*i).cloned().unwrap_or_else(|| AssistantTurn {
            content: vec![text("(script exhausted)")],
            stop_reason: "end_turn".into(),
            usage: None,
        });
        *i += 1;
        Ok(turn)
    }
}

/// A client that streams one text delta then hangs forever (until dropped).
struct HangingClient;

#[async_trait::async_trait]
impl LlmClient for HangingClient {
    fn name(&self) -> &str {
        "hanging"
    }
    async fn complete(
        &self,
        _req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        on_delta(StreamDelta::Text {
            text: "partial answer".into(),
        });
        std::future::pending().await
    }
}

fn deps_with_injections(
    cwd: &str,
    script: Vec<AssistantTurn>,
    injections: focketcode_rs::keys::InjectionQueue,
    requests: Arc<Mutex<Vec<Vec<Message>>>>,
    extra_tool: Option<ToolDef>,
) -> (Arc<FlowDeps>, AgentShared) {
    let mut tools = default_tools();
    if let Some(t) = extra_tool {
        tools.push(t);
    }
    let mut agent = AgentShared::new("test".into());
    agent.messages.push(Message::user_text("start"));
    let client = CapturingClient {
        script,
        i: Mutex::new(0),
        requests,
    };
    let deps = Arc::new(FlowDeps {
        llm: Arc::new(RwLock::new(Arc::new(client))),
        specs: focketcode_rs::harness::to_specs(&tools),
        tools,
        cwd: cwd.into(),
        emit: Arc::new(|_| {}),
        confirm: None,
        max_tool_rounds: 10,
        stream: None,
        reasoning: Arc::new(AtomicBool::new(false)),
        sub_llm: None,
        injections: Some(injections),
        spawn_sub_agent: None,
        spawn_parallel_sub_agents: None,
    });
    (deps, agent)
}

/* ------------------------------ tests ----------------------------------- */

/// 1. A line queued mid-turn (here: by a tool, standing in for the key
///    watcher) is injected into the transcript as a user message before the
///    next model call.
#[tokio::test]
async fn mid_turn_input_is_injected_before_next_model_call() {
    let queue = focketcode_rs::keys::new_injection_queue();
    let requests = Arc::new(Mutex::new(vec![]));
    // A custom tool that queues a user line mid-turn (the key watcher does the
    // same thing when the user types + hits Enter).
    let injector: ToolDef = {
        let q = queue.clone();
        ToolDef {
            name: "inject".into(),
            description: "queue a user line".into(),
            input_schema: json!({"type": "object"}),
            concurrency_safe: false,
            run: Arc::new(move |_args, _ctx| {
                let q = q.clone();
                Box::pin(async move {
                    q.lock().unwrap().push("hold on, also check y".to_string());
                    Ok("queued".to_string())
                })
            }),
        }
    };
    let (deps, agent) = deps_with_injections(
        "irrelevant",
        vec![
            tool_turn("i1", "inject", json!({})),
            text_turn("done"),
        ],
        queue,
        requests.clone(),
        Some(injector),
    );
    let mut shared = serde_json::to_value(&agent).unwrap();
    build_agent_flow(&deps).run(&mut shared, None).await.unwrap();

    // The SECOND model call must include the injected line as a user message,
    // after the tool_result of the injector call.
    let requests = requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let msgs = &requests[1];
    let pos_result = msgs
        .iter()
        .rposition(|m| {
            m.content
                .iter()
                .any(|c| matches!(c, ContentBlock::ToolResult { .. }))
        })
        .expect("tool result present");
    let pos_injected = msgs
        .iter()
        .rposition(|m| {
            m.role == "user"
                && m.content
                    .iter()
                    .any(|c| c.as_text() == Some("hold on, also check y"))
        })
        .expect("injected line present");
    assert!(pos_injected > pos_result, "injected after the tool result");

    // ...and it persists in the final transcript too.
    let agent: AgentShared = serde_json::from_value(shared).unwrap();
    assert!(agent.messages.iter().any(|m| {
        m.role == "user"
            && m.content
                .iter()
                .any(|c| c.as_text() == Some("hold on, also check y"))
    }));
}

/// Lines queued but never reached (turn ends first) stay queued for the REPL.
#[tokio::test]
async fn unreached_injection_stays_queued() {
    let queue = focketcode_rs::keys::new_injection_queue();
    queue.lock().unwrap().push("next prompt".to_string());
    let requests = Arc::new(Mutex::new(vec![]));
    let (deps, agent) = deps_with_injections(
        "irrelevant",
        vec![text_turn("done")],
        queue.clone(),
        requests.clone(),
        None,
    );
    let mut shared = serde_json::to_value(&agent).unwrap();
    build_agent_flow(&deps).run(&mut shared, None).await.unwrap();
    // First (only) Decide call drained the queue into the transcript.
    let requests = requests.lock().unwrap();
    assert!(requests[0].iter().any(|m| {
        m.role == "user" && m.content.iter().any(|c| c.as_text() == Some("next prompt"))
    }));
}

fn harness_with(client: Arc<dyn LlmClient>) -> Harness {
    Harness::new(HarnessOptions {
        provider: "fake".into(),
        model: None,
        max_tool_rounds: 10,
        ask: false,
        tools: None,
        client_override: Some(client),
    })
    .unwrap()
}

/// Cancel the in-flight turn after `after` ms (waits for the token to arm).
fn cancel_soon(harness: &Harness, after: std::time::Duration) {
    let slot = harness.interrupt_handle();
    tokio::spawn(async move {
        loop {
            let token = slot.lock().unwrap().take();
            if let Some(t) = token {
                tokio::time::sleep(after).await;
                t.cancel();
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    });
}

/// 2. ESC/cancel mid-tool: the turn aborts, committed context (assistant turn
///    with the tool call) is kept, and the harness works on the next prompt.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interrupt_keeps_context_and_recovers() {
    let client = Arc::new(ScriptedClient::new(vec![
        tool_turn("b1", "bash", json!({"command": "sleep 5"})),
        text_turn("resumed fine"),
    ]));
    let mut harness = harness_with(client);
    cancel_soon(&harness, std::time::Duration::from_millis(200));

    let outcome = harness.prompt("run the sleeper", Arc::new(|_| {})).await.unwrap();
    assert!(outcome.interrupted, "turn should report interruption");
    // Context so far is kept: user prompt + assistant tool_use turn.
    let roles: Vec<&str> = harness.messages().iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, vec!["user", "assistant"]);
    assert!(harness.messages()[1].content.iter().any(|c| matches!(
        c,
        ContentBlock::ToolUse { name, .. } if name == "bash"
    )));

    // Next prompt works — the conversation resumes from the kept context.
    let outcome2 = harness.prompt("are you there?", Arc::new(|_| {})).await.unwrap();
    assert!(!outcome2.interrupted);
    assert_eq!(outcome2.text, "resumed fine");
    // The full transcript: original prompt, aborted assistant turn, new
    // prompt, new assistant reply.
    let roles: Vec<&str> = harness.messages().iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, vec!["user", "assistant", "user", "assistant"]);
}

/// 3. Interrupt while the model is streaming text: the partial text is kept
///    as a truncated assistant message (not lost).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interrupt_keeps_partial_streamed_text() {
    let mut harness = harness_with(Arc::new(HangingClient));
    cancel_soon(&harness, std::time::Duration::from_millis(100));

    let outcome = harness.prompt("tell me something", Arc::new(|_| {})).await.unwrap();
    assert!(outcome.interrupted);
    let last = harness.messages().last().unwrap();
    assert_eq!(last.role, "assistant");
    assert_eq!(
        last.content.iter().filter_map(ContentBlock::as_text).collect::<String>(),
        "partial answer"
    );
    // And the outcome reports the kept text.
    assert_eq!(outcome.text, "partial answer");
}

/// 4. Flow-level: a cancelled run surfaces Aborted (never swallowed).
#[tokio::test]
async fn flow_abort_is_terminal() {
    let queue = focketcode_rs::keys::new_injection_queue();
    let requests = Arc::new(Mutex::new(vec![]));
    let (deps, agent) = deps_with_injections(
        "irrelevant",
        (0..20)
            .map(|i| tool_turn(&format!("u{i}"), "bash", json!({"command": "true"})))
            .collect(),
        queue,
        requests,
        None,
    );
    let token = focket_rs::CancellationToken::new();
    // A real ESC lands mid-run; a pre-cancelled token exercises the same path
    // deterministically (no timing race in CI).
    token.cancel();
    let mut shared = serde_json::to_value(&agent).unwrap();
    let err = build_agent_flow(&deps)
        .run(&mut shared, Some(token))
        .await
        .unwrap_err();
    assert!(err.is_aborted(), "expected Aborted, got: {err}");
}

/// Emit type helper (unused warnings).
#[allow(dead_code)]
fn _t(e: FlowEvent) -> Value {
    let _ = e;
    json!(null)
}
