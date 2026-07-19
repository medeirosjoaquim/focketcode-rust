//! Recovery tests:
//!   - classify_llm_error: overflow vs transient vs fatal provider strings
//!   - trim_transcript_for_overflow: keeps task + tail, never splits tool pairs
//!   - Decide retries transient errors (pre-stream only), never overflow
//!   - Harness recovers from context overflow: trim + one retry, marker kept
//!   - Cancellation tokens thread into sub-agents and swarms

mod common;
use common::*;
use focketcode_rs::flow::{
    SubAgentOptions, ParallelSwarmOptions, run_parallel_sub_agents, run_sub_agent,
};
use focketcode_rs::harness::Harness;
use focketcode_rs::llm::LlmError;
use focketcode_rs::recovery::{
    LlmErrorKind, OVERFLOW_ELISION_MARKER, classify_llm_error, trim_transcript_for_overflow,
};
use focketcode_rs::types::{
    AssistantTurn, CancellationToken, CompleteRequest, ContentBlock, HarnessOptions, LlmClient,
    Message, StreamDelta,
};
use std::sync::{Arc, Mutex};

/* ------------------------- classification ------------------------------ */

#[test]
fn classifies_context_overflow() {
    for s in [
        "anthropic HTTP 400: {\"error\":{\"message\":\"prompt is too long: 213000 tokens > 200000 maximum\"}}",
        "minimax HTTP 413: {\"error\":{\"type\":\"request_too_large\"}}",
        "zai-coding HTTP 400: {\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"This model's maximum context length is 131072 tokens\"}}",
        "kimi-coding HTTP 400: input is too long",
        "anthropic HTTP 400: request exceeds the context window",
    ] {
        assert_eq!(
            classify_llm_error(s),
            LlmErrorKind::ContextOverflow,
            "for: {s}"
        );
    }
}

#[test]
fn classifies_transient() {
    for s in [
        "anthropic HTTP 429: {\"error\":{\"type\":\"rate_limit_error\"}}",
        "anthropic HTTP 529: overloaded",
        "zai-coding HTTP 500: internal server error",
        "kimi-coding HTTP 503: service unavailable",
        "anthropic HTTP 408: request timeout",
        "zai-coding: error sending request for url (https://api.z.ai/...)",
        "minimax: operation timed out",
    ] {
        assert_eq!(classify_llm_error(s), LlmErrorKind::Transient, "for: {s}");
    }
}

#[test]
fn classifies_fatal() {
    for s in [
        "anthropic HTTP 401: {\"error\":{\"type\":\"authentication_error\"}}",
        "anthropic HTTP 400: {\"error\":{\"message\":\"tools: invalid schema\"}}",
        "zai-coding HTTP 404: model not found",
        "cancelled by user (Ctrl+C)",
        "No API key for provider \"fake\". Run /models to set one.",
    ] {
        assert_eq!(classify_llm_error(s), LlmErrorKind::Fatal, "for: {s}");
    }
}

/* ----------------------------- trimming -------------------------------- */

fn user(t: &str) -> Message {
    Message::user_text(t)
}
fn assistant_tool(id: &str) -> Message {
    Message::assistant(vec![tool_use(id, "read", serde_json::json!({"path": "x"}))])
}
fn user_result(id: &str, content: &str) -> Message {
    Message {
        role: "user".into(),
        content: vec![ContentBlock::ToolResult {
            tool_use_id: id.into(),
            content: content.into(),
            is_error: None,
        }],
    }
}

#[test]
fn trim_keeps_task_tail_and_tool_pairs() {
    let mut msgs = vec![
        user("original task"),
        assistant_tool("a"),
        user_result("a", "result-a"),
        assistant_tool("b"),
        user_result("b", "result-b"),
        user("follow-up question"),
        Message::assistant(vec![text("an answer")]),
        user("latest question"),
    ];
    assert!(trim_transcript_for_overflow(&mut msgs));
    // Original task survives first, then the marker, then a clean tail.
    assert_eq!(msgs[0].content[0].as_text(), Some("original task"));
    assert_eq!(msgs[1].content[0].as_text(), Some(OVERFLOW_ELISION_MARKER));
    assert!(msgs.len() < 8);
    // No orphan tool blocks: every kept ToolResult has its ToolUse kept too,
    // and vice versa.
    let uses: Vec<&str> = msgs
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|c| match c {
            ContentBlock::ToolUse { id, .. } => Some(id.as_str()),
            _ => None,
        })
        .collect();
    let results: Vec<&str> = msgs
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|c| match c {
            ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.as_str()),
            _ => None,
        })
        .collect();
    for id in &results {
        assert!(uses.contains(id), "orphan tool_result {id}");
    }
    for id in &uses {
        assert!(results.contains(id), "orphan tool_use {id}");
    }
}

#[test]
fn trim_too_short_returns_false() {
    let mut msgs = vec![user("a"), Message::assistant(vec![text("b")]), user("c")];
    assert!(!trim_transcript_for_overflow(&mut msgs));
    assert_eq!(msgs.len(), 3);
}

#[test]
fn trim_without_clean_boundary_returns_false() {
    // Only tool-result user messages after the first: nowhere safe to cut.
    let mut msgs = vec![
        user("task"),
        assistant_tool("a"),
        user_result("a", "ra"),
        assistant_tool("b"),
        user_result("b", "rb"),
        Message::assistant(vec![text("done")]),
    ];
    assert!(!trim_transcript_for_overflow(&mut msgs));
    assert_eq!(msgs.len(), 6);
}

/* ------------------------ Decide transient retry ----------------------- */

/// A client that plays back scripted Ok/Err outcomes and counts calls.
struct FlakyClient {
    outcomes: Vec<Result<AssistantTurn, String>>,
    calls: Mutex<usize>,
}

impl FlakyClient {
    fn new(outcomes: Vec<Result<AssistantTurn, String>>) -> Arc<Self> {
        Arc::new(FlakyClient {
            outcomes,
            calls: Mutex::new(0),
        })
    }
    fn calls(&self) -> usize {
        *self.calls.lock().unwrap()
    }
}

#[async_trait::async_trait]
impl LlmClient for FlakyClient {
    fn name(&self) -> &str {
        "flaky"
    }
    async fn complete(
        &self,
        _req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        let i = {
            let mut c = self.calls.lock().unwrap();
            *c += 1;
            *c - 1
        };
        match self.outcomes.get(i).or(self.outcomes.last()) {
            Some(Ok(turn)) => {
                on_delta(StreamDelta::Done {
                    stop_reason: turn.stop_reason.clone(),
                });
                Ok(turn.clone())
            }
            Some(Err(e)) => Err(LlmError::msg(e.clone())),
            None => unreachable!(),
        }
    }
}

/// Emits text (simulating partial streaming) and then fails transiently.
struct StreamThenFailClient {
    calls: Mutex<usize>,
}

#[async_trait::async_trait]
impl LlmClient for StreamThenFailClient {
    fn name(&self) -> &str {
        "stream-then-fail"
    }
    async fn complete(
        &self,
        _req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        *self.calls.lock().unwrap() += 1;
        on_delta(StreamDelta::Text {
            text: "partial...".into(),
        });
        Err(LlmError::msg("fake HTTP 500: boom"))
    }
}

#[tokio::test]
async fn transient_errors_are_retried_until_success() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let client = FlakyClient::new(vec![
        Err("fake HTTP 429: rate limited".into()),
        Err("fake HTTP 529: overloaded".into()),
        Ok(text_turn("made it")),
    ]);
    let tracker = client.clone();
    let (deps, agent) = deps_with_client(&cwd, client);
    let out = run_flow(&deps, &agent).await;
    let last = out.messages.iter().rev().find(|m| m.role == "assistant").unwrap();
    assert_eq!(last.content[0].as_text(), Some("made it"));
    assert_eq!(tracker.calls(), 3, "two retries then success");
}

#[tokio::test]
async fn transient_retry_gives_up_after_two_retries() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let client = FlakyClient::new(vec![Err("fake HTTP 500: down".into())]);
    let tracker = client.clone();
    let (deps, agent) = deps_with_client(&cwd, client);
    let mut shared = serde_json::to_value(&agent).unwrap();
    let err = focketcode_rs::flow::build_agent_flow(&deps)
        .run(&mut shared, None)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("HTTP 500"), "got: {err}");
    assert_eq!(tracker.calls(), 3, "initial try + 2 retries, then give up");
}

#[tokio::test]
async fn no_retry_once_tokens_have_streamed() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let client = Arc::new(StreamThenFailClient {
        calls: Mutex::new(0),
    });
    let (deps, agent) = deps_with_client(&cwd, client.clone());
    let mut shared = serde_json::to_value(&agent).unwrap();
    let _ = focketcode_rs::flow::build_agent_flow(&deps)
        .run(&mut shared, None)
        .await;
    assert_eq!(
        *client.calls.lock().unwrap(),
        1,
        "a failure after partial output must not retry (would double-print)"
    );
}

#[tokio::test]
async fn overflow_is_not_retried_inside_decide() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let client = FlakyClient::new(vec![Err(
        "fake HTTP 400: prompt is too long: 213000 tokens > 200000 maximum".into(),
    )]);
    let tracker = client.clone();
    let (deps, agent) = deps_with_client(&cwd, client);
    let mut shared = serde_json::to_value(&agent).unwrap();
    let err = focketcode_rs::flow::build_agent_flow(&deps)
        .run(&mut shared, None)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("prompt is too long"), "got: {err}");
    assert_eq!(
        tracker.calls(),
        1,
        "overflow bubbles straight to the harness — no in-node retry"
    );
}

/* --------------------- harness overflow recovery ----------------------- */

/// Client that fails the first call with overflow, then captures + answers
/// every later request.
struct OverflowThenOkClient {
    calls: Mutex<usize>,
    captured: Mutex<Vec<Vec<Message>>>,
}

#[async_trait::async_trait]
impl LlmClient for OverflowThenOkClient {
    fn name(&self) -> &str {
        "overflow-then-ok"
    }
    async fn complete(
        &self,
        req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        let n = {
            let mut c = self.calls.lock().unwrap();
            *c += 1;
            *c
        };
        self.captured
            .lock()
            .unwrap()
            .push(req.messages.clone());
        if n == 1 {
            return Err(LlmError::msg(
                "anthropic HTTP 400: prompt is too long: 213000 tokens > 200000 maximum",
            ));
        }
        let turn = text_turn("recovered nicely");
        on_delta(StreamDelta::Done {
            stop_reason: turn.stop_reason.clone(),
        });
        Ok(turn)
    }
}

fn long_transcript() -> Vec<Message> {
    vec![
        user("original task"),
        assistant_tool("a"),
        user_result("a", "result-a"),
        assistant_tool("b"),
        user_result("b", "result-b"),
        user("follow-up question"),
        Message::assistant(vec![text("an answer")]),
        user("another question"),
        Message::assistant(vec![text("another answer")]),
    ]
}

#[tokio::test]
async fn harness_trims_and_retries_once_on_overflow() {
    let client = Arc::new(OverflowThenOkClient {
        calls: Mutex::new(0),
        captured: Mutex::new(vec![]),
    });
    let mut h = Harness::new(HarnessOptions {
        provider: "fake".into(),
        model: None,
        max_tool_rounds: 10,
        ask: false,
        tools: None,
        client_override: Some(client.clone()),
    })
    .unwrap();
    h.seed(long_transcript());
    let outcome = h.prompt("continue please", Arc::new(|_| {})).await.unwrap();
    assert!(outcome.recovered_from_overflow);
    assert!(!outcome.interrupted);
    assert_eq!(outcome.text, "recovered nicely");
    assert_eq!(*client.calls.lock().unwrap(), 2, "overflow, then one retry");

    // The stored transcript was trimmed: original task + marker survive, the
    // oldest tool rounds are gone.
    let msgs = h.messages();
    assert_eq!(msgs[0].content[0].as_text(), Some("original task"));
    assert!(
        msgs.iter().any(|m| m.content.iter().any(|c| c.as_text() == Some(OVERFLOW_ELISION_MARKER))),
        "marker missing from transcript: {msgs:?}"
    );
    assert!(
        !msgs.iter().any(|m| m.content.iter().any(|c| matches!(
            c,
            ContentBlock::ToolResult { content, .. } if content == "result-a"
        ))),
        "oldest tool round should have been elided"
    );

    // And the trimmed transcript is what actually hit the wire on the retry.
    let captured = client.captured.lock().unwrap();
    let retry_msgs = &captured[1];
    assert!(
        retry_msgs.iter().any(|m| m.content.iter().any(|c| c.as_text() == Some(OVERFLOW_ELISION_MARKER))),
        "retry request should carry the marker"
    );
    assert!(
        retry_msgs.len() < captured[0].len(),
        "retry request should be smaller than the overflowing one"
    );
}

/* ------------------- cancellation into sub-agents ---------------------- */

#[tokio::test]
async fn sub_agent_aborts_cooperatively_on_cancelled_token() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let (deps, _agent) = deps_for(&cwd, vec![text_turn("never reached")]);
    let token = CancellationToken::new();
    token.cancel();
    let err = run_sub_agent(&deps, "do x", SubAgentOptions::general(), Some(token))
        .await
        .unwrap_err();
    assert!(err.is_aborted(), "got: {err}");
}

#[tokio::test]
async fn swarm_aborts_cooperatively_on_cancelled_token() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let (deps, _agent) = deps_for(&cwd, vec![text_turn("never reached")]);
    let token = CancellationToken::new();
    token.cancel();
    let err = run_parallel_sub_agents(
        &deps,
        vec!["t1".into(), "t2".into()],
        ParallelSwarmOptions::default(),
        Some(token),
    )
    .await
    .unwrap_err();
    assert!(err.is_aborted(), "got: {err}");
}
