//! Tests for the status line: JSON input
//! shape + usage math, the built-in default line, the command runner contract,
//! and the off/unset/empty/default matrix.

use focketcode_rs::statusline::{
    StatusLineCtx, build_status_line_input, compute_status_line, default_status_line,
    run_status_line,
};
use focketcode_rs::types::Usage;

fn ctx(cwd: &str) -> StatusLineCtx {
    StatusLineCtx {
        provider_id: "fake".into(),
        model_id: "fake-1".into(),
        provider_display_name: "Fake (offline, no API key)".into(),
        cwd: cwd.into(),
        session_id: "abc123".into(),
        usage: Usage {
            // Cumulative input (cost) is large; the current window occupancy
            // is only 25 — the gauge must use the latter.
            input_tokens: 250,
            output_tokens: 7,
            context_tokens: 25,
        },
        context_window: Some(100),
    }
}

#[test]
fn input_json_shape_and_usage_math() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let input = build_status_line_input(&ctx(&cwd));
    let json = serde_json::to_value(&input).unwrap();
    assert_eq!(json["session_id"], "abc123");
    assert_eq!(json["model"]["id"], "fake-1");
    assert_eq!(json["model"]["display_name"], "fake-1");
    assert_eq!(json["provider"]["id"], "fake");
    assert_eq!(
        json["provider"]["display_name"],
        "Fake (offline, no API key)"
    );
    assert_eq!(json["workspace"]["current_dir"], serde_json::json!(cwd));
    assert!(
        json["workspace"]["git_branch"].is_null(),
        "temp dir is no repo"
    );
    assert_eq!(json["context_window"]["total_input_tokens"], 250);
    assert_eq!(json["context_window"]["total_output_tokens"], 7);
    assert_eq!(json["context_window"]["context_tokens"], 25);
    assert_eq!(json["context_window"]["context_window_size"], 100);
    // Gauge is occupancy (25/100), NOT cumulative input (250/100).
    assert_eq!(json["context_window"]["used_percentage"], 25);
    assert_eq!(json["context_window"]["remaining_percentage"], 75);
    assert!(json["version"].as_str().unwrap().contains('.'));
}

#[test]
fn default_line_parts() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let input = build_status_line_input(&ctx(&cwd));
    let line = default_status_line(&input);
    let basename = cwd.rsplit('/').next().unwrap().to_string();
    assert_eq!(line, format!("fake/fake-1 · {basename} · ctx 25%"));

    // No context window → no ctx segment.
    let mut c = ctx(&cwd);
    c.context_window = None;
    let input = build_status_line_input(&c);
    assert!(input.context_window.used_percentage.is_none());
    assert_eq!(
        default_status_line(&input),
        format!("fake/fake-1 · {basename}")
    );
}

#[tokio::test]
async fn runner_contract_stdin_json_first_stdout_line() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let input = build_status_line_input(&ctx(&cwd));
    // `cat` echoes the JSON back; first (only) line is the whole object.
    let line = run_status_line("cat", &input).await.unwrap();
    assert!(line.contains("\"session_id\":\"abc123\""), "got: {line}");
    assert!(line.contains("\"used_percentage\":25"));

    // First line wins when the command prints several.
    let line = run_status_line("printf 'one\\ntwo\\n'", &input)
        .await
        .unwrap();
    assert_eq!(line, "one");

    // Non-zero exit / missing command → None.
    assert!(run_status_line("exit 3", &input).await.is_none());
    assert!(
        run_status_line("definitely-not-a-real-command-xyz", &input)
            .await
            .is_none()
    );
}

#[tokio::test]
async fn off_unset_empty_default_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_string_lossy().into_owned();
    let c = ctx(&cwd);
    // "off" disables the line entirely.
    assert!(compute_status_line(Some("off"), &c).await.is_none());
    // Unset (None) and empty → built-in default.
    assert!(
        compute_status_line(None, &c)
            .await
            .unwrap()
            .starts_with("fake/fake-1 · ")
    );
    assert!(
        compute_status_line(Some(""), &c)
            .await
            .unwrap()
            .starts_with("fake/fake-1 · ")
    );
    // "default" forces the built-in.
    assert!(
        compute_status_line(Some("default"), &c)
            .await
            .unwrap()
            .starts_with("fake/fake-1 · ")
    );
    // A custom command runs; its stdout is the line.
    assert_eq!(
        compute_status_line(Some("echo custom-line"), &c)
            .await
            .unwrap(),
        "custom-line"
    );
    // A broken command silently falls back to the built-in default.
    assert!(
        compute_status_line(Some("exit 1"), &c)
            .await
            .unwrap()
            .starts_with("fake/fake-1 · ")
    );
}
