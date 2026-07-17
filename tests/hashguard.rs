//! Tests for the hash-guarded edit feature (minimal port of oh-my-pi hashline's
//! snapshot tag): `read` reports a 4-hex content hash, `edit` verifies it before
//! applying and refuses stale anchors naming the CURRENT hash.
//! (Port of tests/hashguard.test.ts.)

mod common;
use common::*;
use focketcode_rs::tools::{compute_file_hash, default_tools};
use focketcode_rs::types::{ToolContext, ToolDef};
use serde_json::json;

fn tool_named(name: &str) -> ToolDef {
    default_tools()
        .into_iter()
        .find(|t| t.name == name)
        .unwrap()
}

fn ctx(cwd: &str) -> ToolContext {
    ToolContext {
        cwd: cwd.to_string(),
        ..Default::default()
    }
}

async fn run_tool(tool: &ToolDef, args: serde_json::Value, ctx: ToolContext) -> String {
    (tool.run)(args, ctx).await.unwrap()
}

/* ------------------------------ unit: hash ------------------------------ */

#[test]
fn hash_format_and_determinism() {
    let h = compute_file_hash("hello world\n");
    assert!(
        regex::Regex::new(r"^[0-9A-F]{4}$").unwrap().is_match(&h),
        "4 uppercase hex chars, got {h}"
    );
    assert_eq!(compute_file_hash("hello world\n"), h, "deterministic");
    assert_ne!(compute_file_hash("hello world!"), h, "content-sensitive");
    assert_eq!(
        compute_file_hash(""),
        compute_file_hash(""),
        "empty input stable"
    );
}

/* ------------------------------ unit: read ------------------------------ */

#[tokio::test]
async fn read_header_reports_lines_and_hash() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let content = "alpha\nbeta\ngamma\n";
    std::fs::write(dir.path().join("r.txt"), content).unwrap();
    let read = tool_named("read");
    let out = run_tool(&read, json!({"path": "r.txt"}), ctx(&cwd)).await;
    let mut parts = out.splitn(2, '\n');
    let header = parts.next().unwrap();
    let body = parts.next().unwrap();
    assert_eq!(
        header,
        format!("r.txt (4 lines, #{})", compute_file_hash(content))
    );
    assert_eq!(body, content);
}

#[tokio::test]
async fn read_out_of_cwd_uses_dotdot_relative_header() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let outside = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(outside.path(), "x\n").unwrap();
    let read = tool_named("read");
    let out = run_tool(
        &read,
        json!({"path": outside.path().to_string_lossy()}),
        ctx(&cwd),
    )
    .await;
    let header = out.split('\n').next().unwrap();
    let re = regex::Regex::new(r"^\.\./.* \(2 lines, #[0-9A-F]{4}\)$").unwrap();
    assert!(
        re.is_match(header),
        "expected ../-relative header, got: {header}"
    );
}

/* ------------------------------ unit: edit ------------------------------ */

#[tokio::test]
async fn edit_hash_guard_flow() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let edit = tool_named("edit");
    std::fs::write(dir.path().join("e.txt"), "alpha\nbeta\ngamma\n").unwrap();
    let h = compute_file_hash("alpha\nbeta\ngamma\n");

    // Correct hash (with '#' prefix, lowercased) applies; result chains the new hash.
    let r1 = run_tool(
        &edit,
        json!({"path": "e.txt", "edits": [{"oldText": "beta", "newText": "BETA"}], "hash": format!("#{}", h.to_lowercase())}),
        ctx(&cwd),
    )
    .await;
    assert_eq!(
        std::fs::read_to_string(dir.path().join("e.txt")).unwrap(),
        "alpha\nBETA\ngamma\n"
    );
    let re =
        regex::Regex::new(r"Applied 1 edit\(s\) to e\.txt\. New hash #([0-9A-F]{4})\.").unwrap();
    let caps = re.captures(&r1).expect("result chains new hash");
    let new_hash = caps[1].to_string();

    // Chained edit using the returned hash works without a re-read.
    run_tool(
        &edit,
        json!({"path": "e.txt", "edits": [{"oldText": "gamma", "newText": "GAMMA"}], "hash": new_hash}),
        ctx(&cwd),
    )
    .await;
    assert_eq!(
        std::fs::read_to_string(dir.path().join("e.txt")).unwrap(),
        "alpha\nBETA\nGAMMA\n"
    );

    // Stale hash → refused, names the CURRENT hash, file untouched.
    let before = std::fs::read_to_string(dir.path().join("e.txt")).unwrap();
    let r2 = run_tool(
        &edit,
        json!({"path": "e.txt", "edits": [{"oldText": "alpha", "newText": "ALPHA"}], "hash": h}),
        ctx(&cwd),
    )
    .await;
    let stale_re = regex::Regex::new(
        r"changed since hash #[0-9A-F]{4} was captured \(current hash #[0-9A-F]{4}\)",
    )
    .unwrap();
    assert!(stale_re.is_match(&r2), "got: {r2}");
    assert!(r2.contains(&format!("current hash #{}", compute_file_hash(&before))));
    assert_eq!(
        std::fs::read_to_string(dir.path().join("e.txt")).unwrap(),
        before,
        "file untouched"
    );

    // No hash → backwards-compatible (applies unguarded).
    let r3 = run_tool(
        &edit,
        json!({"path": "e.txt", "edits": [{"oldText": "alpha", "newText": "ALPHA"}]}),
        ctx(&cwd),
    )
    .await;
    assert!(r3.contains("Applied 1 edit(s)"));
}

/* ------------------------- flow: read→edit loop ------------------------- */

#[tokio::test]
async fn flow_read_then_anchored_edit() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    std::fs::write(dir.path().join("f.txt"), "one\ntwo\nthree\n").unwrap();
    let h = compute_file_hash("one\ntwo\nthree\n");
    let (deps, agent) = deps_for(
        &cwd,
        vec![
            tool_turn("r", "read", json!({"path": "f.txt"})),
            tool_turn(
                "e",
                "edit",
                json!({"path": "f.txt", "edits": [{"oldText": "two", "newText": "TWO"}], "hash": h}),
            ),
            text_turn("done"),
        ],
    );
    run_flow(&deps, &agent).await;
    assert_eq!(
        std::fs::read_to_string(dir.path().join("f.txt")).unwrap(),
        "one\nTWO\nthree\n"
    );
}

#[tokio::test]
async fn flow_stale_hash_refused_loop_completes() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    std::fs::write(dir.path().join("f.txt"), "one\nTWO\nthree\n").unwrap();
    let stale = compute_file_hash("some earlier content");
    let (deps, agent) = deps_for(
        &cwd,
        vec![
            tool_turn(
                "e",
                "edit",
                json!({"path": "f.txt", "edits": [{"oldText": "one", "newText": "ONE"}], "hash": stale}),
            ),
            text_turn("ok, re-reading"),
        ],
    );
    let agent = run_flow(&deps, &agent).await;
    let result = last_tool_result(&agent);
    let re = regex::Regex::new(
        r"changed since hash #[0-9A-F]{4} was captured \(current hash #[0-9A-F]{4}\)",
    )
    .unwrap();
    assert!(re.is_match(&result), "got: {result}");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("f.txt")).unwrap(),
        "one\nTWO\nthree\n",
        "file untouched"
    );
}
