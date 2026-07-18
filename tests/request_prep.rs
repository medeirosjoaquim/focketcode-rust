//! Request-time context preparation tests (thinking strip + tool-result
//! elision). Pure-function tests over `prepare_request_messages` — the stored
//! transcript is never mutated, only the wire view is shaped.

use focketcode_rs::request_prep::{
    DUPLICATE_TOOL_RESULT_MARKER, ElisionConfig, STALE_TOOL_RESULT_MARKER,
    prepare_request_messages,
};
use focketcode_rs::types::{ContentBlock, Message};

fn user_text(s: &str) -> Message {
    Message::user_text(s)
}

fn assistant_text(s: &str) -> Message {
    Message::assistant(vec![ContentBlock::Text { text: s.into() }])
}

fn assistant_thinking(s: &str) -> Message {
    Message::assistant(vec![ContentBlock::Thinking {
        thinking: s.into(),
        signature: Some("sig".into()),
    }])
}

fn tool_result(id: &str, content: &str) -> Message {
    Message {
        role: "user".into(),
        content: vec![ContentBlock::ToolResult {
            tool_use_id: id.into(),
            content: content.into(),
            is_error: None,
        }],
    }
}

fn result_text(m: &Message, block: usize) -> &str {
    match &m.content[block] {
        ContentBlock::ToolResult { content, .. } => content.as_str(),
        other => panic!("expected tool_result, got {other:?}"),
    }
}

const BIG: usize = 3000;

fn cfg() -> ElisionConfig {
    ElisionConfig {
        enabled: true,
        keep_recent: 2,
        min_chars: 2000,
        elide_duplicates: true,
    }
}

#[test]
fn disabled_config_returns_input_untouched() {
    let messages = vec![assistant_thinking("deep thoughts"), tool_result("a", &"x".repeat(BIG))];
    let off = ElisionConfig {
        enabled: false,
        ..cfg()
    };
    let out = prepare_request_messages(&messages, &off);
    assert_eq!(out, messages);
}

#[test]
fn thinking_blocks_are_stripped_but_text_survives() {
    let messages = vec![
        user_text("hi"),
        Message::assistant(vec![
            ContentBlock::Thinking {
                thinking: "reasoning…".into(),
                signature: Some("sig".into()),
            },
            ContentBlock::Text {
                text: "answer".into(),
            },
        ]),
    ];
    let out = prepare_request_messages(&messages, &cfg());
    assert_eq!(out.len(), 2);
    assert_eq!(out[1].content.len(), 1);
    assert_eq!(out[1].content[0].as_text().unwrap(), "answer");
}

#[test]
fn thinking_only_assistant_messages_are_dropped() {
    let messages = vec![
        user_text("one"),
        assistant_thinking("only thoughts"),
        user_text("two"),
    ];
    let out = prepare_request_messages(&messages, &cfg());
    assert_eq!(out.len(), 2);
    assert!(out.iter().all(|m| m.role == "user"));
}

#[test]
fn tool_use_blocks_survive_thinking_strip() {
    let messages = vec![Message::assistant(vec![
        ContentBlock::Thinking {
            thinking: "plan".into(),
            signature: None,
        },
        ContentBlock::ToolUse {
            id: "t1".into(),
            name: "read".into(),
            input: serde_json::json!({"path": "a"}),
        },
    ])];
    let out = prepare_request_messages(&messages, &cfg());
    assert_eq!(out.len(), 1);
    assert!(matches!(out[0].content[0], ContentBlock::ToolUse { .. }));
}

#[test]
fn stale_tool_results_are_elided_beyond_keep_recent() {
    let messages = vec![
        tool_result("a", &"a".repeat(BIG)),
        tool_result("b", &"b".repeat(BIG)),
        tool_result("c", &"c".repeat(BIG)),
        tool_result("d", &"d".repeat(BIG)),
    ];
    let out = prepare_request_messages(&messages, &cfg());
    assert_eq!(result_text(&out[0], 0), STALE_TOOL_RESULT_MARKER);
    assert_eq!(result_text(&out[1], 0), STALE_TOOL_RESULT_MARKER);
    assert_eq!(result_text(&out[2], 0), "c".repeat(BIG));
    assert_eq!(result_text(&out[3], 0), "d".repeat(BIG));
}

#[test]
fn small_stale_results_are_kept() {
    let messages = vec![tool_result("a", "tiny"), tool_result("b", &"b".repeat(BIG))];
    let out = prepare_request_messages(&messages, &cfg());
    assert_eq!(result_text(&out[0], 0), "tiny");
    assert_eq!(result_text(&out[1], 0), "b".repeat(BIG));
}

#[test]
fn duplicate_results_are_elided_regardless_of_recency() {
    let big = "same-file-contents".repeat(200); // > min_chars
    let messages = vec![
        tool_result("first", &big),
        tool_result("other", &"z".repeat(BIG)),
        tool_result("second", &big),
    ];
    let out = prepare_request_messages(&messages, &cfg());
    assert_eq!(result_text(&out[0], 0), DUPLICATE_TOOL_RESULT_MARKER);
    assert_eq!(result_text(&out[2], 0), big);
}

#[test]
fn duplicate_elision_can_be_disabled() {
    let big = "x".repeat(BIG);
    let messages = vec![tool_result("first", &big), tool_result("second", &big)];
    let no_dup = ElisionConfig {
        elide_duplicates: false,
        keep_recent: 8,
        ..cfg()
    };
    let out = prepare_request_messages(&messages, &no_dup);
    assert_eq!(result_text(&out[0], 0), big);
    assert_eq!(result_text(&out[1], 0), big);
}

#[test]
fn elision_preserves_block_fields() {
    let messages = vec![
        Message {
            role: "user".into(),
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "err_call".into(),
                content: "e".repeat(BIG),
                is_error: Some(true),
            }],
        },
        tool_result("recent", &"r".repeat(BIG)),
    ];
    let out = prepare_request_messages(
        &messages,
        &ElisionConfig {
            keep_recent: 1,
            ..cfg()
        },
    );
    match &out[0].content[0] {
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => {
            assert_eq!(tool_use_id, "err_call");
            assert_eq!(content, STALE_TOOL_RESULT_MARKER);
            assert_eq!(*is_error, Some(true));
        }
        other => panic!("expected tool_result, got {other:?}"),
    }
}

#[test]
fn multiple_results_in_one_message_are_counted_individually() {
    let packed = Message {
        role: "user".into(),
        content: vec![
            ContentBlock::ToolResult {
                tool_use_id: "a".into(),
                content: "a".repeat(BIG),
                is_error: None,
            },
            ContentBlock::ToolResult {
                tool_use_id: "b".into(),
                content: "b".repeat(BIG),
                is_error: None,
            },
        ],
    };
    let messages = vec![packed, tool_result("c", &"c".repeat(BIG))];
    // keep_recent = 2 → only the FIRST of the packed pair is stale.
    let out = prepare_request_messages(&messages, &cfg());
    assert_eq!(result_text(&out[0], 0), STALE_TOOL_RESULT_MARKER);
    assert_eq!(result_text(&out[0], 1), "b".repeat(BIG));
    assert_eq!(result_text(&out[1], 0), "c".repeat(BIG));
}

#[test]
fn deterministic_and_non_mutating() {
    let messages = vec![
        assistant_thinking("t"),
        assistant_text("a"),
        tool_result("a", &"a".repeat(BIG)),
        tool_result("b", &"b".repeat(BIG)),
    ];
    let snapshot = messages.clone();
    let first = prepare_request_messages(&messages, &cfg());
    let second = prepare_request_messages(&messages, &cfg());
    assert_eq!(messages, snapshot);
    assert_eq!(first, second);
}
