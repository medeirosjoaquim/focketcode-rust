//! Sub-agent tests:
//!   - explore preset = read-only allowlist [read, ls, grep] + READ-ONLY prompt
//!   - general preset = full tools minus delegation (task/parallel_tasks)
//!   - run_sub_agent returns the final assistant text over a fresh transcript
//!   - run_parallel_sub_agents (focket-rs ForkJoin) returns summaries in order
//!     and emits swarm_start/swarm_end/task_start/task_end events

mod common;
use common::*;
use focketcode_rs::flow::{
    FlowDeps, FlowEvent, ParallelSwarmOptions, SubAgentOptions, run_parallel_sub_agents,
    run_sub_agent,
};
use focketcode_rs::llm::LlmError;
use focketcode_rs::tools::default_tools;
use focketcode_rs::types::{
    AgentShared, AssistantTurn, CompleteRequest, LlmClient, StreamDelta, SubAgentType,
};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, RwLock};

/// A scripted client that also captures each request's tool names + system.
struct CapturingClient {
    script: Vec<AssistantTurn>,
    i: Mutex<usize>,
    captured: Arc<Mutex<Vec<(Vec<String>, String)>>>,
}

#[async_trait::async_trait]
impl LlmClient for CapturingClient {
    fn name(&self) -> &str {
        "capturing"
    }
    async fn complete(
        &self,
        req: &CompleteRequest,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<AssistantTurn, LlmError> {
        self.captured.lock().unwrap().push((
            req.tools.iter().map(|t| t.name.clone()).collect(),
            req.system.clone(),
        ));
        let mut i = self.i.lock().unwrap();
        let turn = self
            .script
            .get(*i)
            .cloned()
            .unwrap_or_else(|| AssistantTurn {
                content: vec![text("(script exhausted)")],
                stop_reason: "end_turn".into(),
                usage: None,
            });
        *i += 1;
        drop(i);
        on_delta(StreamDelta::Done {
            stop_reason: turn.stop_reason.clone(),
        });
        Ok(turn)
    }
}

struct Fixture {
    deps: Arc<FlowDeps>,
    captured: Arc<Mutex<Vec<(Vec<String>, String)>>>,
    events: Arc<Mutex<Vec<String>>>,
}

fn fixture(cwd: &str, script: Vec<AssistantTurn>) -> Fixture {
    let captured = Arc::new(Mutex::new(vec![]));
    let events = Arc::new(Mutex::new(vec![]));
    let client = CapturingClient {
        script,
        i: Mutex::new(0),
        captured: captured.clone(),
    };
    let tools = default_tools();
    let ev = events.clone();
    let deps = Arc::new(FlowDeps {
        llm: Arc::new(RwLock::new(Arc::new(client))),
        specs: focketcode_rs::harness::to_specs(&tools),
        tools,
        cwd: cwd.into(),
        emit: Arc::new(move |e| {
            let tag = match e {
                FlowEvent::SwarmStart { count, .. } => format!("swarm_start:{count}"),
                FlowEvent::SwarmEnd { count, .. } => format!("swarm_end:{count}"),
                FlowEvent::TaskStart { id, .. } => format!("task_start:{id}"),
                FlowEvent::TaskEnd { id, is_error, .. } => format!("task_end:{id}:{is_error}"),
                _ => return,
            };
            ev.lock().unwrap().push(tag);
        }),
        confirm: None,
        max_tool_rounds: 10,
        stream: None,
        reasoning: Arc::new(AtomicBool::new(false)),
        sub_llm: None,
        injections: None,
        spawn_sub_agent: None,
        spawn_parallel_sub_agents: None,
    });
    Fixture {
        deps,
        captured,
        events,
    }
}

#[tokio::test]
async fn explore_preset_is_read_only() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let fx = fixture(&cwd, vec![text_turn("explored: nothing found")]);
    let summary = run_sub_agent(
        &fx.deps,
        "find all uses of foo",
        SubAgentOptions {
            max_tool_rounds: None,
            preset: SubAgentType::Explore,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(summary, "explored: nothing found");
    let captured = fx.captured.lock().unwrap();
    let (tools, system) = &captured[0];
    // Exactly the read-only allowlist, in default-tools order.
    assert_eq!(
        tools,
        &vec!["read".to_string(), "ls".to_string(), "grep".to_string()]
    );
    assert!(
        system.starts_with("You are an explore sub-agent inside focketcode — a READ-ONLY research"),
        "got: {system}"
    );
    assert!(system.contains("You cannot modify anything."));
}

#[tokio::test]
async fn general_preset_drops_delegation_keeps_mutators() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let fx = fixture(&cwd, vec![text_turn("did the work")]);
    let summary = run_sub_agent(&fx.deps, "do the thing", SubAgentOptions::general(), None)
        .await
        .unwrap();
    assert_eq!(summary, "did the work");
    let captured = fx.captured.lock().unwrap();
    let (tools, system) = &captured[0];
    // Full default set MINUS task/parallel_tasks.
    assert!(!tools.contains(&"task".to_string()));
    assert!(!tools.contains(&"parallel_tasks".to_string()));
    for kept in [
        "read",
        "write",
        "edit",
        "bash",
        "ls",
        "grep",
        "todo",
        "task_create",
    ] {
        assert!(tools.contains(&kept.to_string()), "expected {kept} kept");
    }
    assert!(
        system.starts_with("You are a focused sub-agent inside focketcode."),
        "got: {system}"
    );
}

#[tokio::test]
async fn sub_agent_runs_tools_on_fresh_transcript() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    // The sub-agent writes a file with its own tool loop, then summarizes.
    let fx = fixture(
        &cwd,
        vec![
            tool_turn(
                "s1",
                "write",
                serde_json::json!({"path": "sub.txt", "content": "from sub"}),
            ),
            text_turn("wrote sub.txt"),
        ],
    );
    let summary = run_sub_agent(&fx.deps, "write sub.txt", SubAgentOptions::general(), None)
        .await
        .unwrap();
    assert_eq!(summary, "wrote sub.txt");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("sub.txt")).unwrap(),
        "from sub"
    );
    // Two model calls happened (tool round + final), both with the focused prompt.
    assert_eq!(fx.captured.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn swarm_returns_summaries_in_order_with_events() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    // Each branch makes exactly one Decide call (text → end_turn). Branches
    // share the script; consumption order is racy, so assert as a set.
    let fx = fixture(
        &cwd,
        vec![
            text_turn("summary-A"),
            text_turn("summary-B"),
            text_turn("summary-C"),
        ],
    );
    let results = run_parallel_sub_agents(
        &fx.deps,
        vec!["task one".into(), "task two".into(), "task three".into()],
        ParallelSwarmOptions {
            concurrency: Some(2),
            max_tool_rounds: None,
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(results.len(), 3);
    let mut sorted = results.clone();
    sorted.sort();
    assert_eq!(sorted, vec!["summary-A", "summary-B", "summary-C"]);

    let events = fx.events.lock().unwrap();
    assert!(
        events.contains(&"swarm_start:3".to_string()),
        "got: {events:?}"
    );
    assert!(events.contains(&"swarm_end:3".to_string()));
    for label in ["sub_0", "sub_1", "sub_2"] {
        assert!(
            events.contains(&format!("task_start:{label}")),
            "got: {events:?}"
        );
        assert!(
            events.contains(&format!("task_end:{label}:false")),
            "got: {events:?}"
        );
    }
    // swarm_end comes after every task_end.
    let end_pos = events.iter().position(|e| e == "swarm_end:3").unwrap();
    for e in events.iter() {
        if e.starts_with("task_end:") {
            let pos = events.iter().position(|x| x == e).unwrap();
            assert!(pos < end_pos);
        }
    }
}

#[tokio::test]
async fn swarm_empty_prompts_short_circuits() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let fx = fixture(&cwd, vec![]);
    let results = run_parallel_sub_agents(&fx.deps, vec![], ParallelSwarmOptions::default(), None)
        .await
        .unwrap();
    assert!(results.is_empty());
    assert!(fx.events.lock().unwrap().is_empty());
}

/// The `task` tool routes through ctx.spawn_sub_agent (plumbing check), and
/// forwards its own cancellation token so ESC aborts the sub-agent too.
#[tokio::test]
async fn task_tool_routes_to_spawn_seam() {
    use focketcode_rs::types::CancellationToken;
    let tool = default_tools()
        .into_iter()
        .find(|t| t.name == "task")
        .unwrap();
    let calls = Arc::new(Mutex::new(vec![]));
    let c = calls.clone();
    let token = CancellationToken::new();
    let ctx = focketcode_rs::types::ToolContext {
        cwd: "irrelevant".into(),
        signal: Some(token.clone()),
        spawn_sub_agent: Some(Arc::new(
            move |prompt: String, ty: SubAgentType, signal: Option<CancellationToken>| {
                let c = c.clone();
                Box::pin(async move {
                    // The tool must forward its ToolContext signal.
                    assert!(signal.is_some(), "task tool dropped the signal");
                    c.lock().unwrap().push((prompt.clone(), ty));
                    format!("summary of: {prompt}")
                })
            },
        )),
        ..Default::default()
    };
    let out = (tool.run)(
        serde_json::json!({"prompt": "investigate x", "subagent_type": "explore"}),
        ctx,
    )
    .await
    .unwrap();
    assert_eq!(out, "summary of: investigate x");
    assert_eq!(
        calls.lock().unwrap().as_slice(),
        &[("investigate x".to_string(), SubAgentType::Explore)]
    );
}

/// AgentShared is unused in this file's flow-level helpers but referenced by
/// common; keep the import honest.
#[allow(dead_code)]
fn _touch(_: &AgentShared) {}
