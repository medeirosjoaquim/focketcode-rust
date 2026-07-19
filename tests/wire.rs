//! Wire-level tests for the two real LLM clients, against canned SSE streams
//! served by a one-shot local HTTP server: verifies request shape, SSE
//! parsing, tool-call reassembly,
//! usage capture, and the Anthropic↔OpenAI message translation.

use focketcode_rs::llm::{AnthropicClient, ClientOpts, OpenAiCompatibleClient};
use focketcode_rs::providers::AuthScheme;
use focketcode_rs::types::{
    CompleteRequest, ContentBlock, LlmClient, Message, StreamDelta, ToolSpec,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::oneshot;

/// Serve exactly one HTTP request with the canned body; returns the base URL
/// and a receiver for the raw request text (headers + body).
async fn serve_once(content_type: &str, body: String) -> (String, oneshot::Receiver<String>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = oneshot::channel::<String>();
    let ct = content_type.to_string();
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        // Read headers, then exactly Content-Length bytes of body.
        let mut header_end = None;
        let mut content_length = 0usize;
        loop {
            let n = sock.read(&mut chunk).await.unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if header_end.is_none() {
                if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                    header_end = Some(pos + 4);
                    let headers = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                    for line in headers.split("\r\n") {
                        if let Some(v) = line.strip_prefix("content-length:") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
            if let Some(end) = header_end {
                if buf.len() >= end + content_length {
                    break;
                }
            }
        }
        let request = String::from_utf8_lossy(&buf).into_owned();
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: {ct}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        sock.write_all(response.as_bytes()).await.unwrap();
        sock.shutdown().await.unwrap();
        let _ = tx.send(request);
    });
    (format!("http://127.0.0.1:{port}"), rx)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn opts(base_url: &str) -> ClientOpts {
    ClientOpts {
        api_key: "sk-test".into(),
        base_url: base_url.to_string(),
        model: "test-model".into(),
        auth_scheme: AuthScheme::Bearer,
        headers: vec![],
        max_tokens: None,
        disable_thinking: false,
    }
}

fn request(messages: Vec<Message>) -> CompleteRequest {
    CompleteRequest {
        system: "SYS".into(),
        messages,
        tools: vec![ToolSpec {
            name: "read".into(),
            description: "Read a file.".into(),
            input_schema: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        }],
        max_tokens: None,
        signal: None,
    }
}

fn body_of(request: &str) -> Value {
    let pos = request.find("\r\n\r\n").unwrap();
    serde_json::from_str(&request[pos + 4..]).unwrap()
}

/* ------------------------------- OpenAI -------------------------------- */

#[tokio::test]
async fn openai_sse_tool_call_reassembly_and_request_shape() {
    let sse = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"pa\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"th\\\":\\\"x.txt\\\"}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":5}}\n\n",
        "data: [DONE]\n\n",
    );
    let (base, rx) = serve_once("text/event-stream", sse.replace("\\n", "\n")).await;
    let client = OpenAiCompatibleClient::new(opts(&base), "zai-coding");

    // Anthropic-shape history to translate: assistant w/ tool_use, then a user
    // turn with a tool_result + text.
    let messages = vec![
        Message::assistant(vec![
            ContentBlock::Text {
                text: "prev".into(),
            },
            ContentBlock::ToolUse {
                id: "t1".into(),
                name: "read".into(),
                input: json!({"path": "a"}),
            },
        ]),
        Message {
            role: "user".into(),
            content: vec![
                ContentBlock::ToolResult {
                    tool_use_id: "t1".into(),
                    content: "out".into(),
                    is_error: Some(true),
                },
                ContentBlock::Text {
                    text: "next".into(),
                },
            ],
        },
    ];
    let deltas = std::sync::Mutex::new(Vec::<String>::new());
    let turn = client
        .complete(&request(messages), &|d| {
            if let StreamDelta::Text { text } = d {
                deltas.lock().unwrap().push(text);
            }
        })
        .await
        .unwrap();

    // Assembled turn: text block, then the tool_use with reassembled args.
    assert_eq!(turn.stop_reason, "tool_use");
    assert_eq!(turn.content.len(), 2);
    assert_eq!(turn.content[0].as_text().unwrap(), "Hello");
    match &turn.content[1] {
        ContentBlock::ToolUse { id, name, input } => {
            assert_eq!(id, "call_1");
            assert_eq!(name, "read");
            assert_eq!(*input, json!({"path": "x.txt"}));
        }
        other => panic!("expected tool_use, got {other:?}"),
    }
    let usage = turn.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (11, 5));
    assert_eq!(deltas.lock().unwrap().join(""), "Hello");

    // Request shape: auth header, translation, tools, streaming flags.
    let raw = rx.await.unwrap();
    assert!(
        raw.to_lowercase().contains("authorization: bearer sk-test"),
        "got: {raw}"
    );
    assert!(
        raw.starts_with("POST /chat/completions "),
        "got: {}",
        raw.lines().next().unwrap_or("")
    );
    let body = body_of(&raw);
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["stream"], true);
    assert_eq!(body["tool_choice"], "auto");
    assert_eq!(body["max_tokens"], 4096);
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert_eq!(body["tools"][0]["type"], "function");
    assert_eq!(body["tools"][0]["function"]["name"], "read");
    assert_eq!(
        body["tools"][0]["function"]["parameters"],
        json!({"type": "object", "properties": {"path": {"type": "string"}}})
    );
    let msgs = body["messages"].as_array().unwrap();
    assert_eq!(msgs[0], json!({"role": "system", "content": "SYS"}));
    assert_eq!(msgs[1]["role"], "assistant");
    assert_eq!(msgs[1]["content"], "prev");
    assert_eq!(
        msgs[1]["tool_calls"][0],
        json!({"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}})
    );
    assert_eq!(
        msgs[2],
        json!({"role": "tool", "tool_call_id": "t1", "content": "out"})
    );
    assert_eq!(msgs[3], json!({"role": "user", "content": "next"}));
    // Thinking is not disabled by default (opts.disable_thinking = false).
    assert!(body.get("thinking").is_none(), "got: {body}");
}

#[tokio::test]
async fn openai_reasoning_content_streams_as_thinking_and_is_not_stored() {
    // GLM-style stream: reasoning_content chunks precede the real content.
    let sse = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"think \"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hard\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n",
    );
    let (base, rx) = serve_once("text/event-stream", sse.to_string()).await;
    let mut o = opts(&base);
    o.disable_thinking = true;
    let client = OpenAiCompatibleClient::new(o, "zai-coding");

    let think = std::sync::Mutex::new(String::new());
    let turn = client
        .complete(&request(vec![Message::user_text("hi")]), &|d| {
            if let StreamDelta::Thinking { text } = d {
                think.lock().unwrap().push_str(&text);
            }
        })
        .await
        .unwrap();

    // Reasoning surfaced live as Thinking deltas...
    assert_eq!(think.lock().unwrap().as_str(), "think hard");
    // ...but is NOT stored in the turn (no Thinking block, only the answer).
    assert_eq!(turn.content.len(), 1);
    assert_eq!(turn.content[0].as_text().unwrap(), "answer");
    assert!(
        !turn
            .content
            .iter()
            .any(|b| matches!(b, ContentBlock::Thinking { .. })),
        "reasoning must not enter the stored transcript"
    );

    // Request carried the thinking-disabled switch.
    let raw = rx.await.unwrap();
    let body = body_of(&raw);
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
}

/* ------------------------------ Anthropic ------------------------------ */

#[tokio::test]
async fn anthropic_provider_gets_prompt_cache_breakpoints() {
    let sse = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
    );
    let (base, rx) = serve_once("text/event-stream", sse.to_string()).await;
    let client = AnthropicClient::new(opts(&base), "anthropic");
    client
        .complete(&request(vec![Message::user_text("hi")]), &|_| {})
        .await
        .unwrap();

    let raw = rx.await.unwrap();
    let body = body_of(&raw);
    // system becomes a block array carrying an ephemeral breakpoint.
    assert_eq!(
        body["system"],
        json!([{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}])
    );
    // last tool + last block of the last message carry the other breakpoints.
    assert_eq!(
        body["tools"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
}

#[tokio::test]
async fn anthropic_sse_assembly_usage_and_headers() {
    let sse = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read\",\"input\":{}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"b.txt\\\"}\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":7}}\n\n",
    );
    let (base, rx) = serve_once("text/event-stream", sse.to_string()).await;
    let mut o = opts(&base);
    o.api_key = "sk-ant".into();
    o.auth_scheme = AuthScheme::XApiKey;
    o.headers = vec![("User-Agent".into(), "KimiCLI/1.5".into())];
    o.disable_thinking = true;
    let client = AnthropicClient::new(o, "kimi-coding");

    let deltas = std::sync::Mutex::new(Vec::<String>::new());
    let turn = client
        .complete(&request(vec![Message::user_text("hi")]), &|d| match d {
            StreamDelta::Text { text } => deltas.lock().unwrap().push(format!("text:{text}")),
            StreamDelta::ToolUseStart { name, .. } => {
                deltas.lock().unwrap().push(format!("tool:{name}"))
            }
            _ => {}
        })
        .await
        .unwrap();

    assert_eq!(turn.stop_reason, "tool_use");
    assert_eq!(turn.content.len(), 2);
    assert_eq!(turn.content[0].as_text().unwrap(), "Hi");
    match &turn.content[1] {
        ContentBlock::ToolUse { id, name, input } => {
            assert_eq!(id, "toolu_1");
            assert_eq!(name, "read");
            assert_eq!(*input, json!({"path": "b.txt"}));
        }
        other => panic!("expected tool_use, got {other:?}"),
    }
    let usage = turn.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (10, 7));
    assert_eq!(deltas.lock().unwrap().join("|"), "text:Hi|tool:read");

    let raw = rx.await.unwrap();
    assert!(
        raw.starts_with("POST /v1/messages "),
        "got: {}",
        raw.lines().next().unwrap_or("")
    );
    let lower = raw.to_lowercase();
    assert!(lower.contains("x-api-key: sk-ant"), "headers: {raw}");
    assert!(
        lower.contains("anthropic-version: 2023-06-01"),
        "headers: {raw}"
    );
    assert!(raw.contains("user-agent: KimiCLI/1.5"), "headers: {raw}");
    let body = body_of(&raw);
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["system"], "SYS");
    assert_eq!(body["stream"], true);
    assert_eq!(body["max_tokens"], 4096);
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
    assert_eq!(body["tools"][0]["name"], "read");
    assert_eq!(body["messages"][0]["role"], "user");
}

/* --------------------------- HTTP error path ---------------------------- */

#[tokio::test]
async fn non_ok_response_is_an_error() {
    let (base, _rx) = serve_once("application/json", "{\"error\":\"nope\"}".into()).await;
    let client = OpenAiCompatibleClient::new(opts(&base), "zai-coding");
    // Force a 404 by targeting a server that already served its one request:
    // instead, craft a fresh server with a 500.
    drop(client);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 65536];
        let _ = sock.read(&mut buf).await;
        sock.write_all(b"HTTP/1.1 500 Internal Server Error\r\ncontent-length: 9\r\nconnection: close\r\n\r\nboom boom").await.unwrap();
        sock.shutdown().await.unwrap();
    });
    let client =
        OpenAiCompatibleClient::new(opts(&format!("http://127.0.0.1:{port}")), "zai-coding");
    let err = client
        .complete(&request(vec![]), &|_| {})
        .await
        .unwrap_err();
    assert_eq!(err.to_string(), "zai-coding HTTP 500: boom boom");
}

/* --------------------------- cancellation ------------------------------- */

/// Serve SSE response headers, then hold the body open forever (a stalled
/// provider): the connection stays up, no bytes ever arrive.
async fn serve_stalled() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 4096];
        let _ = socket.read(&mut buf).await;
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";
        let _ = socket.write_all(head.as_bytes()).await;
        tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
    });
    format!("http://127.0.0.1:{port}")
}

#[tokio::test]
async fn cancelling_the_signal_aborts_a_stalled_stream() {
    let base = serve_stalled().await;
    let client = AnthropicClient::new(opts(&base), "kimi-coding");
    let token = focketcode_rs::types::CancellationToken::new();
    let cancel = token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        cancel.cancel();
    });
    let mut req = request(vec![Message::user_text("hi")]);
    req.signal = Some(token);
    let started = std::time::Instant::now();
    let err = client.complete(&req, &|_| {}).await.unwrap_err();
    assert!(err.to_string().contains("cancelled"), "got: {err}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(10),
        "cancellation took too long"
    );
}
