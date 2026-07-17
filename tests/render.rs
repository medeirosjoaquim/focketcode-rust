//! Tests for the terminal renderer's pure functions (port of the testable
//! parts of tests/render.test.ts): inline markdown, the MarkdownStream state
//! machine, wrapping, result bodies, tool categories.

use focketcode_rs::render::{
    MarkdownStream, ToolCategory, format_inline, render_thinking_block, result_body, tool_category,
    wrap_text,
};

/// Env is process-global and tests run in parallel threads → serialize all
/// env-mutating tests in this binary behind one lock.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Every test forces color on (same value → no cross-test env race); piped
/// test output would otherwise be NO_COLOR.
fn force_color() {
    // SAFETY: test-only; serialized by ENV_LOCK.
    unsafe { std::env::set_var("FOCKETCODE_FORCE_COLOR", "1") };
}

#[test]
fn inline_code_bold_italic() {
    let _g = ENV_LOCK.lock().unwrap();
    force_color();
    assert_eq!(format_inline("a `code` b"), "a \x1b[36mcode\x1b[0m b");
    assert_eq!(format_inline("x **bold** y"), "x \x1b[1mbold\x1b[0m y");
    assert_eq!(format_inline("x *it* y"), "x \x1b[3mit\x1b[0m y");
    // Markers stripped even for mixed content on one line.
    assert_eq!(
        format_inline("`a` and **b** and *c*"),
        "\x1b[36ma\x1b[0m and \x1b[1mb\x1b[0m and \x1b[3mc\x1b[0m"
    );
}

#[test]
fn markdown_stream_line_buffering() {
    let _g = ENV_LOCK.lock().unwrap();
    force_color();
    let mut md = MarkdownStream::new();
    // Partial line → no output until newline.
    assert_eq!(md.push("hello"), "");
    assert_eq!(md.push(" world\n"), "hello world\n");
    assert_eq!(md.flush(), "");

    // Headers: bold(cyan(inline)).
    assert_eq!(
        md.push("## Title here\n"),
        "\x1b[1m\x1b[36mTitle here\x1b[0m\x1b[0m\n"
    );

    // Fences: marker dim, content cyan raw (no inline styling).
    assert_eq!(md.push("```rust\n"), "\x1b[2;37m```rust\x1b[0m\n");
    assert_eq!(
        md.push("let **x** = 1;\n"),
        "\x1b[36mlet **x** = 1;\x1b[0m\n"
    );
    assert_eq!(md.push("```\n"), "\x1b[2;37m```\x1b[0m\n");

    // Quotes: dim gutter + stripped marker.
    assert_eq!(
        md.push("> note\n"),
        "\x1b[2;37m│ \x1b[0m\x1b[2;37mnote\x1b[0m\n"
    );

    // Rules: 24 dashes, dim.
    assert_eq!(
        md.push("---\n"),
        format!("\x1b[2;37m{}\x1b[0m\n", "─".repeat(24))
    );

    // Inline styling applies on regular lines.
    assert_eq!(md.push("use `grep`\n"), "use \x1b[36mgrep\x1b[0m\n");

    // Flush renders a trailing partial line without newline.
    assert_eq!(md.push("tail"), "");
    assert_eq!(md.flush(), "tail");
}

#[test]
fn wrap_text_behaviour() {
    let _g = ENV_LOCK.lock().unwrap();
    force_color();
    assert_eq!(wrap_text("short", 10), vec!["short"]);
    assert_eq!(wrap_text("hello world", 5), vec!["hello", "world"]);
    // Long words hard-split.
    assert_eq!(wrap_text("abcdefghij", 4), vec!["abcd", "efgh", "ij"]);
    // Mixed: wrap then split.
    assert_eq!(
        wrap_text("aa bbbbbbb cc", 4),
        vec!["aa", "bbbb", "bbb", "cc"]
    );
}

#[test]
fn thinking_block_shape() {
    let _g = ENV_LOCK.lock().unwrap();
    force_color();
    let out = render_thinking_block("line one\nline two");
    assert!(out.starts_with("\x1b[2;37m  💭\x1b[0m\n"), "got: {out:?}");
    assert!(out.contains("\x1b[2;37m  │ \x1b[0m\x1b[2;37mline one\x1b[0m"));
    assert!(out.contains("\x1b[2;37m  │ \x1b[0m\x1b[2;37mline two\x1b[0m"));
}

#[test]
fn result_body_head_and_summary() {
    let _g = ENV_LOCK.lock().unwrap();
    force_color();
    assert_eq!(result_body("", 8), "");
    let short = result_body("a\nb", 8);
    assert_eq!(
        short,
        "\x1b[2;37m  │ \x1b[0m\x1b[2;37ma\x1b[0m\n\x1b[2;37m  │ \x1b[0m\x1b[2;37mb\x1b[0m"
    );
    let long: String = (1..=10)
        .map(|i| format!("l{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let body = result_body(&long, 8);
    assert!(body.contains("\x1b[2;37ml8\x1b[0m"));
    assert!(!body.contains("l9\x1b[0m\n\x1b[2;37m  │ \x1b[0m\x1b[2;37ml10"));
    assert!(body.ends_with("\x1b[2;37m  │ … 2 more lines\x1b[0m"));
    // Singular: 1 more line.
    let nine: String = (1..=9)
        .map(|i| format!("l{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(result_body(&nine, 8).ends_with("\x1b[2;37m  │ … 1 more line\x1b[0m"));
}

#[test]
fn tool_category_mapping() {
    let _g = ENV_LOCK.lock().unwrap();
    force_color();
    for name in ["read", "ls", "grep", "task_list", "task_get"] {
        assert_eq!(tool_category(name), ToolCategory::Read, "{name}");
    }
    for name in ["task", "parallel_tasks"] {
        assert_eq!(tool_category(name), ToolCategory::Delegate, "{name}");
    }
    for name in ["write", "edit", "bash", "todo", "task_create", "nope"] {
        assert_eq!(tool_category(name), ToolCategory::Write, "{name}");
    }
}

#[test]
fn no_color_respected() {
    let _g = ENV_LOCK.lock().unwrap();
    // With NO_COLOR set (and no force), styling is stripped but markers too.
    // SAFETY: test-only; serialized by ENV_LOCK.
    unsafe {
        std::env::remove_var("FOCKETCODE_FORCE_COLOR");
        std::env::set_var("NO_COLOR", "1");
    }
    assert_eq!(format_inline("a `code` b"), "a code b");
    assert_eq!(result_body("x", 8), "  │ x");
    // Restore the forced default for any later tests in this binary.
    force_color();
    unsafe { std::env::remove_var("NO_COLOR") };
}
