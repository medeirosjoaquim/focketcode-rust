//! Tests for the features ported from free-code (Claude Code):
//!   1. tasks.rs — the file-backed persistent task store (blocks/blockedBy).
//!   2. partition_tool_calls — concurrency-safe batching in RunTools.
//!   3. The todo tool's verification nudge.
//!   4. The task_create/update/list/get tool wrappers (validation, errors).
//!   5. The task tool's sub-agent availability plumbing.
//! (Port of tests/tasks.test.ts.)

mod common;
use common::*;
use focketcode_rs::flow::partition_tool_calls;
use focketcode_rs::tasks::{self, CreateTaskInput, TaskPatch, TaskStatus};
use focketcode_rs::tools::default_tools;
use focketcode_rs::types::{PendingToolCall, Todo, TodoStatus, ToolContext, ToolDef};
use serde_json::json;
use std::sync::{Arc, Mutex, OnceLock};

/// One shared temp store dir for the whole test binary; the env var is set to
/// the SAME value from every test that needs it (set_var is idempotent here,
/// and tasks.rs reads it lazily at call time).
static STORE_DIR: OnceLock<tempfile::TempDir> = OnceLock::new();

fn store_dir() -> &'static str {
    let dir = STORE_DIR.get_or_init(|| tempfile::tempdir().unwrap());
    // SAFETY: test-only; every call sets the identical value.
    unsafe { std::env::set_var("FOCKETCODE_TASKS_DIR", dir.path()) };
    dir.path().to_str().unwrap()
}

/// A unique "cwd" per test → a unique store file inside the shared store dir.
fn unique_cwd(name: &str) -> String {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join(name).to_string_lossy().into_owned();
    std::mem::forget(d); // keep the dir alive for the duration of the process
    p
}

fn create(cwd: &str, subject: &str, description: &str) -> tasks::Task {
    tasks::create_task(
        cwd,
        CreateTaskInput {
            subject: subject.into(),
            description: description.into(),
            active_form: None,
            metadata: None,
        },
    )
}

/* ------------------------------- the store ------------------------------ */

#[test]
fn store_crud_and_dependencies() {
    store_dir();
    let cwd = unique_cwd("crud");

    // create + list + get
    let t1 = create(&cwd, "First task", "do it");
    let t2 = create(&cwd, "Second task", "do that too");
    assert_eq!((t1.id, t2.id), (1, 2));
    assert_eq!(t1.status, TaskStatus::Pending);
    assert_eq!(tasks::list_tasks(&cwd, None).len(), 2);
    assert_eq!(tasks::get_task(&cwd, 1).unwrap().subject, "First task");
    assert!(tasks::get_task(&cwd, 999).is_none());

    // update fields + metadata merge
    let updated = tasks::update_task(
        &cwd,
        1,
        TaskPatch {
            subject: Some("First task (renamed)".into()),
            description: Some("new desc".into()),
            metadata: Some([("k".to_string(), "v".to_string())].into_iter().collect()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(updated.subject, "First task (renamed)");
    assert_eq!(updated.metadata.as_ref().unwrap().get("k").unwrap(), "v");

    // dependency edges are symmetric
    tasks::update_task(
        &cwd,
        2,
        TaskPatch {
            add_blocked_by: Some(vec![1]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(tasks::get_task(&cwd, 2).unwrap().blocked_by, vec![1]);
    assert_eq!(tasks::get_task(&cwd, 1).unwrap().blocks, vec![2]);

    // blocked-claim rejection: can't go in_progress while blocker incomplete
    let err = tasks::update_task(
        &cwd,
        2,
        TaskPatch {
            status: Some(TaskStatus::InProgress),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        err.contains("task #2 is blocked by #1 \"First task (renamed)\" (pending). Complete the blocker(s) first."),
        "got: {err}"
    );

    // complete the blocker → claim succeeds
    tasks::update_task(
        &cwd,
        1,
        TaskPatch {
            status: Some(TaskStatus::Completed),
            ..Default::default()
        },
    )
    .unwrap();
    let claimed = tasks::update_task(
        &cwd,
        2,
        TaskPatch {
            status: Some(TaskStatus::InProgress),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(claimed.status, TaskStatus::InProgress);

    // unknown ids produce errors, not crashes
    assert!(
        tasks::update_task(
            &cwd,
            999,
            TaskPatch {
                status: Some(TaskStatus::Completed),
                ..Default::default()
            }
        )
        .is_err()
    );
    assert_eq!(
        tasks::update_task(
            &cwd,
            1,
            TaskPatch {
                add_blocks: Some(vec![999]),
                ..Default::default()
            }
        )
        .unwrap_err(),
        "task #999 not found (addBlocks)"
    );
    assert_eq!(
        tasks::update_task(
            &cwd,
            1,
            TaskPatch {
                add_blocked_by: Some(vec![999]),
                ..Default::default()
            }
        )
        .unwrap_err(),
        "task #999 not found (addBlockedBy)"
    );

    // delete strips references; ids are never reused
    tasks::update_task(
        &cwd,
        2,
        TaskPatch {
            deleted: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tasks::get_task(&cwd, 2).is_none());
    assert!(tasks::get_task(&cwd, 1).unwrap().blocks.is_empty());
    let t3 = create(&cwd, "Third task", "after delete");
    assert_eq!(t3.id, 3, "high-water mark — ids never reused");
}

#[test]
fn store_format_task_list() {
    store_dir();
    let cwd = unique_cwd("fmt");
    assert_eq!(
        tasks::format_task_list(&cwd, None),
        "No tasks. Create one with task_create."
    );
    create(&cwd, "Alpha", "a");
    create(&cwd, "Beta", "b");
    tasks::update_task(
        &cwd,
        2,
        TaskPatch {
            add_blocked_by: Some(vec![1]),
            ..Default::default()
        },
    )
    .unwrap();
    let out = tasks::format_task_list(&cwd, None);
    let mut lines = out.split('\n');
    assert_eq!(
        lines.next().unwrap(),
        "2 task(s) (0 done, 0 in progress, 2 pending)"
    );
    assert_eq!(lines.next().unwrap(), "☐ #1 [pending] Alpha — blocks #2");
    assert_eq!(
        lines.next().unwrap(),
        "☐ #2 [pending] Beta — blocked by #1 \"Alpha\""
    );
}

#[test]
fn store_format_task_detail() {
    store_dir();
    let cwd = unique_cwd("detail");
    let t = create(&cwd, "Alpha", "the alpha task");
    let out = tasks::format_task(&cwd, &t);
    assert!(out.starts_with("#1 [pending] Alpha\n"), "got: {out}");
    assert!(out.contains("description: the alpha task"));
    assert!(out.contains("created: "));
    assert!(out.contains("updated: "));
}

/* ------------------------- partition (RunTools) ------------------------- */

fn tc(id: &str, name: &str) -> PendingToolCall {
    PendingToolCall {
        id: id.into(),
        name: name.into(),
        input: json!({}),
    }
}

#[test]
fn partition_groups_consecutive_safe_calls() {
    let (deps, _agent) = deps_for("irrelevant", vec![]);
    let groups = partition_tool_calls(
        &[
            tc("1", "read"),
            tc("2", "grep"),
            tc("3", "write"),
            tc("4", "read"),
            tc("5", "ls"),
            tc("6", "bash"),
            tc("7", "task_list"),
        ],
        &deps,
    );
    // safe(read,grep) | write | safe(read,ls) | bash | safe(task_list)
    let ids: Vec<Vec<String>> = groups
        .iter()
        .map(|g| g.iter().map(|t| t.id.clone()).collect())
        .collect();
    assert_eq!(
        ids,
        vec![
            vec!["1".to_string(), "2".to_string()],
            vec!["3".to_string()],
            vec!["4".to_string(), "5".to_string()],
            vec!["6".to_string()],
            vec!["7".to_string()],
        ]
    );

    // Unknown tools are treated as unsafe (serial singletons).
    let unknown = partition_tool_calls(&[tc("x", "nope"), tc("y", "read")], &deps);
    let lens: Vec<usize> = unknown.iter().map(|g| g.len()).collect();
    assert_eq!(lens, vec![1, 1]);
}

/* --------------------------- todo verify nudge -------------------------- */

fn tool_named(name: &str) -> ToolDef {
    default_tools()
        .into_iter()
        .find(|t| t.name == name)
        .unwrap()
}

fn todo_args(items: &[(&str, &str)]) -> serde_json::Value {
    json!({
        "todos": items.iter().map(|(content, status)| json!({
            "content": content, "status": status,
        })).collect::<Vec<_>>()
    })
}

fn ctx_with_todos(cwd: &str, prev: Vec<Todo>) -> ToolContext {
    let prev = Arc::new(Mutex::new(prev));
    ToolContext {
        cwd: cwd.into(),
        get_todos: Some(Arc::new(move || prev.lock().unwrap().clone())),
        update_todos: Some(Arc::new(|_| {})),
        ..Default::default()
    }
}

fn completed(content: &str) -> Todo {
    Todo {
        content: content.into(),
        status: TodoStatus::Completed,
        active_form: None,
    }
}

#[tokio::test]
async fn todo_nudge_fires_on_3_unverified_closes() {
    let todo = tool_named("todo");
    // Closing 3+ items with no verify-ish step → nudge appended.
    let r1 = (todo.run)(
        todo_args(&[
            ("a", "completed"),
            ("b", "completed"),
            ("c", "completed"),
            ("d", "completed"),
        ]),
        ctx_with_todos("irrelevant", vec![completed("a")]),
    )
    .await
    .unwrap();
    assert!(
        r1.contains("no verification step"),
        "3 fresh closes without verify → nudge, got: {r1}"
    );

    // A verify-ish item anywhere in the list suppresses the nudge.
    let r2 = (todo.run)(
        todo_args(&[
            ("a", "completed"),
            ("b", "completed"),
            ("c", "completed"),
            ("Run the test suite", "pending"),
        ]),
        ctx_with_todos("irrelevant", vec![]),
    )
    .await
    .unwrap();
    assert!(!r2.contains("no verification step"));

    // Fewer than 3 fresh closes → no nudge.
    let r3 = (todo.run)(
        todo_args(&[("a", "completed"), ("b", "completed")]),
        ctx_with_todos("irrelevant", vec![]),
    )
    .await
    .unwrap();
    assert!(!r3.contains("no verification step"));
}

/* --------------------------- tool wrappers ------------------------------ */

#[tokio::test]
async fn task_create_update_list_get_wrappers() {
    store_dir();
    let cwd = unique_cwd("wrappers");
    let create_tool = tool_named("task_create");
    let update_tool = tool_named("task_update");
    let list_tool = tool_named("task_list");
    let get_tool = tool_named("task_get");
    let plain_ctx = || ToolContext {
        cwd: cwd.clone(),
        ..Default::default()
    };

    // validation
    let r = (create_tool.run)(json!({"subject": "", "description": "d"}), plain_ctx())
        .await
        .unwrap();
    assert_eq!(r, "Error: `subject` is required.");
    let r = (create_tool.run)(json!({"subject": "s", "description": ""}), plain_ctx())
        .await
        .unwrap();
    assert_eq!(r, "Error: `description` is required.");

    // create
    let r = (create_tool.run)(
        json!({"subject": "Write tests", "description": "cover the store", "metadata": {"prio": "high"}}),
        plain_ctx(),
    )
    .await
    .unwrap();
    assert_eq!(r, "Created task #1: Write tests");

    // update validation + success
    let r = (update_tool.run)(json!({"id": 1, "status": "bogus"}), plain_ctx())
        .await
        .unwrap();
    assert_eq!(
        r,
        "Error: invalid status \"bogus\". Use pending|in_progress|completed|deleted."
    );
    let r = (update_tool.run)(json!({"id": 1, "status": "completed"}), plain_ctx())
        .await
        .unwrap();
    assert_eq!(r, "Updated task #1 [completed] Write tests");

    // list + get
    let r = (list_tool.run)(json!({}), plain_ctx()).await.unwrap();
    assert!(
        r.contains("1 task(s) (1 done, 0 in progress, 0 pending)"),
        "got: {r}"
    );
    let r = (list_tool.run)(json!({"status": "bogus"}), plain_ctx())
        .await
        .unwrap();
    assert_eq!(
        r,
        "Error: invalid status \"bogus\". Use pending|in_progress|completed."
    );
    let r = (get_tool.run)(json!({"id": 1}), plain_ctx()).await.unwrap();
    assert!(r.contains("#1 [completed] Write tests"), "got: {r}");
    assert!(r.contains("metadata: {\"prio\":\"high\"}"), "got: {r}");
    let r = (get_tool.run)(json!({"id": 99}), plain_ctx())
        .await
        .unwrap();
    assert_eq!(r, "Error: task #99 not found.");

    // delete via status
    let r = (update_tool.run)(json!({"id": 1, "status": "deleted"}), plain_ctx())
        .await
        .unwrap();
    assert_eq!(r, "Deleted task #1.");
}

#[tokio::test]
async fn task_tool_availability_validation() {
    let task_tool = tool_named("task");
    // No spawn seam → unavailable.
    let r = (task_tool.run)(
        json!({"prompt": "x"}),
        ToolContext {
            cwd: "irrelevant".into(),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(r.contains("not available"), "got: {r}");
    // Missing prompt → required error (with the seam present).
    let r = (task_tool.run)(
        json!({}),
        ToolContext {
            cwd: "irrelevant".into(),
            spawn_sub_agent: Some(Arc::new(|p, _t| Box::pin(async move { p }))),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!(r.contains("`prompt` is required"), "got: {r}");
}

/* -------------------- flow integration: result order -------------------- */

#[tokio::test]
async fn flow_tool_results_preserve_call_order() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    // Two safe reads (parallel group) + one unsafe write, one more safe read.
    std::fs::write(dir.path().join("x.txt"), "x-content").unwrap();
    let (deps, agent) = deps_for(
        &cwd,
        vec![
            AssistantTurn {
                content: vec![
                    tool_use("a", "read", json!({"path": "x.txt"})),
                    tool_use("b", "read", json!({"path": "x.txt"})),
                    tool_use("c", "write", json!({"path": "y.txt", "content": "y"})),
                    tool_use("d", "read", json!({"path": "x.txt"})),
                ],
                stop_reason: "tool_use".into(),
                usage: None,
            },
            text_turn("done"),
        ],
    );
    let agent = run_flow(&deps, &agent).await;
    let results_msg = agent
        .messages
        .iter()
        .rev()
        .find(|m| {
            m.role == "user"
                && m.content
                    .iter()
                    .any(|c| matches!(c, focketcode_rs::types::ContentBlock::ToolResult { .. }))
        })
        .unwrap();
    let ids: Vec<String> = results_msg
        .content
        .iter()
        .filter_map(|c| match c {
            focketcode_rs::types::ContentBlock::ToolResult { tool_use_id, .. } => {
                Some(tool_use_id.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(ids, vec!["a", "b", "c", "d"]);
}

use focketcode_rs::types::AssistantTurn;
