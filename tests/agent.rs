//! Integration test: exercises the REAL focket-rs agent loop with a scripted
//! client that chains MULTIPLE tool rounds (write → read → done), plus edit,
//! grep, and the cycle-guard budget. (Port of tests/agent.test.ts.)
//!
//! This proves the Decide↔RunTools cycle, parallel tool calls, the HITL deny
//! path, and the maxToolRounds guard — without any API key.

mod common;
use common::*;
use serde_json::json;

/// 1. Multi-round loop: write a file, then read it back to verify.
#[tokio::test]
async fn multi_round_write_read_done() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let (deps, agent) = deps_for(
        &cwd,
        vec![
            AssistantTurn {
                content: vec![
                    text("I'll create the file."),
                    tool_use(
                        "t1",
                        "write",
                        json!({"path": "hello.txt", "content": "hello world\nline two"}),
                    ),
                ],
                stop_reason: "tool_use".into(),
                usage: None,
            },
            tool_turn("t2", "read", json!({"path": "hello.txt"})),
            text_turn("Done — file verified."),
        ],
    );
    let agent = run_flow(&deps, &agent).await;
    let written = std::fs::read_to_string(dir.path().join("hello.txt")).unwrap();
    assert_eq!(written, "hello world\nline two");
    // 2 tool rounds, transcript grew across them.
    let user_turns = agent.messages.iter().filter(|m| m.role == "user").count();
    assert_eq!(agent.tool_rounds, 2);
    assert!(user_turns >= 2, "expected >=2 tool-result turns");
}

/// 2. edit tool: unique exact replacement.
#[tokio::test]
async fn edit_unique_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    std::fs::write(dir.path().join("e.txt"), "alpha\nbeta\ngamma\n").unwrap();
    let (deps, agent) = deps_for(
        &cwd,
        vec![
            tool_turn(
                "e1",
                "edit",
                json!({"path": "e.txt", "edits": [{"oldText": "beta", "newText": "BETA"}]}),
            ),
            text_turn("edited"),
        ],
    );
    run_flow(&deps, &agent).await;
    assert_eq!(
        std::fs::read_to_string(dir.path().join("e.txt")).unwrap(),
        "alpha\nBETA\ngamma\n"
    );
}

/// 3. edit error path: non-unique oldText.
#[tokio::test]
async fn edit_rejects_non_unique() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    std::fs::write(dir.path().join("dup.txt"), "x\nx\n").unwrap();
    let (deps, agent) = deps_for(
        &cwd,
        vec![
            tool_turn(
                "d1",
                "edit",
                json!({"path": "dup.txt", "edits": [{"oldText": "x", "newText": "y"}]}),
            ),
            text_turn("ok"),
        ],
    );
    let agent = run_flow(&deps, &agent).await;
    let result = last_tool_result(&agent);
    assert!(
        result.contains("not unique"),
        "expected non-unique error, got: {result}"
    );
}

/// 4. grep tool (ripgrep or the recursive fallback).
#[tokio::test]
async fn grep_finds_pattern() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    std::fs::write(dir.path().join("g1.ts"), "export const FOO = 1;\n").unwrap();
    std::fs::write(dir.path().join("g2.ts"), "export const BAR = 2;\n").unwrap();
    let (deps, agent) = deps_for(
        &cwd,
        vec![
            tool_turn("g", "grep", json!({"pattern": "FOO", "path": "."})),
            text_turn("done"),
        ],
    );
    let agent = run_flow(&deps, &agent).await;
    let res = last_tool_result(&agent);
    let re = regex::Regex::new(r"g1\.ts:1:.*FOO").unwrap();
    assert!(re.is_match(&res), "expected FOO match, got: {res}");
}

/// 5. Cycle guard: model loops forever → budget caps it cleanly.
#[tokio::test]
async fn cycle_guard_caps_loop() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let script: Vec<AssistantTurn> = (0..20)
        .map(|i| tool_turn(&format!("u{i}"), "bash", json!({"command": "echo loop"})))
        .collect();
    let (deps, agent) = deps_for_extra(&cwd, script, 3, None);
    let agent = run_flow(&deps, &agent).await;
    assert_eq!(agent.tool_rounds, 3, "should stop at budget");
}

/// 6. HITL deny: confirm returns false → error result, loop still finishes.
#[tokio::test]
async fn hitl_deny_error_result() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let confirm: focketcode_rs::flow::ConfirmFn =
        std::sync::Arc::new(|_tc| Box::pin(async move { false }));
    let (deps, agent) = deps_for_extra(
        &cwd,
        vec![
            tool_turn("h", "bash", json!({"command": "echo nope"})),
            text_turn("ok"),
        ],
        10,
        Some(confirm),
    );
    let agent = run_flow(&deps, &agent).await;
    assert_eq!(last_tool_result(&agent), "Tool call denied by user.");
}

/// 7. Multiple tool calls in one round (RunTools partitions + executes all).
#[tokio::test]
async fn multiple_calls_one_round() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let (deps, agent) = deps_for(
        &cwd,
        vec![
            AssistantTurn {
                content: vec![
                    tool_use("p1", "write", json!({"path": "a.txt", "content": "a"})),
                    tool_use("p2", "write", json!({"path": "b.txt", "content": "b"})),
                    tool_use("p3", "write", json!({"path": "c.txt", "content": "c"})),
                ],
                stop_reason: "tool_use".into(),
                usage: None,
            },
            text_turn("done"),
        ],
    );
    run_flow(&deps, &agent).await;
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "a"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "b"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("c.txt")).unwrap(),
        "c"
    );
}

use focketcode_rs::types::AssistantTurn;
