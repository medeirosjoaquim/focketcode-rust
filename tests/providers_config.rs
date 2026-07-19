//! Tests for the provider registry + credential storage.
//! Env-dependent assertions live in ONE test
//! function so they can't race each other (env is process-global).

use focketcode_rs::config;
use focketcode_rs::llm::{LlmError, create_client};
use focketcode_rs::providers::{Protocol, find_model, get_provider, provider_models, providers};

#[test]
fn registry_contents() {
    // 5 providers in catalog order.
    let ids: Vec<&str> = providers().iter().map(|p| p.id).collect();
    assert_eq!(
        ids,
        vec!["fake", "anthropic", "zai-coding", "kimi-coding", "minimax"]
    );

    let kimi = get_provider("kimi-coding").unwrap();
    assert_eq!(kimi.protocol, Protocol::Anthropic);
    assert_eq!(kimi.base_url, "https://api.kimi.com/coding");
    assert_eq!(kimi.api_key_env, "KIMI_API_KEY");
    // Kimi's required User-Agent header.
    assert_eq!(kimi.headers, &[("User-Agent", "KimiCLI/1.5")]);
    // K3: 1M context; thinking is disabled on the wire rather than budgeted for.
    let k3 = find_model(kimi, "k3").unwrap();
    assert_eq!(k3.context_window, Some(1048576));
    assert_eq!(k3.max_tokens, Some(32768));
    assert!(k3.disable_thinking);
    assert!(!k3.reasoning);

    let zai = get_provider("zai-coding").unwrap();
    assert_eq!(zai.protocol, Protocol::OpenAi);
    assert_eq!(zai.base_url, "https://open.bigmodel.cn/api/coding/paas/v4");

    let minimax = get_provider("minimax").unwrap();
    assert_eq!(minimax.protocol, Protocol::Anthropic);
    assert_eq!(minimax.base_url, "https://api.minimax.io/anthropic");

    let anthropic = get_provider("anthropic").unwrap();
    assert_eq!(provider_models(anthropic)[0].id, "claude-3-5-sonnet-latest");

    assert!(get_provider("nope").is_none());
}

/// All env/config-touching tests in one place (sequential within this fn).
#[test]
fn keys_defaults_and_factory() {
    let dir = tempfile::tempdir().unwrap();
    // Save + override the environment (test-only; single test fn → no races).
    let saved_kimi = std::env::var("KIMI_API_KEY").ok();
    let saved_anthropic = std::env::var("ANTHROPIC_API_KEY").ok();
    let saved_cfg = std::env::var("FOCKETCODE_CONFIG_DIR").ok();
    unsafe {
        std::env::set_var("FOCKETCODE_CONFIG_DIR", dir.path());
        std::env::remove_var("KIMI_API_KEY");
        std::env::remove_var("ANTHROPIC_API_KEY");
    }

    // No key anywhere → resolve None, has_key false.
    assert!(config::resolve_key("kimi-coding").is_none());
    assert!(!config::has_key("kimi-coding"));

    // Env fallback.
    unsafe { std::env::set_var("KIMI_API_KEY", "env-key") };
    assert_eq!(
        config::resolve_key("kimi-coding").as_deref(),
        Some("env-key")
    );
    assert!(config::has_key("kimi-coding"));

    // Stored key wins over env.
    config::set_key("kimi-coding", "  stored-key  ");
    assert_eq!(
        config::resolve_key("kimi-coding").as_deref(),
        Some("stored-key")
    );
    // ...and it persisted (trimmed) to the config file.
    let cfg = config::load_config();
    assert_eq!(cfg.keys.get("kimi-coding").unwrap(), "stored-key");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.path().join("config.json"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600, "config is mode 0600");
    }

    // set_default persists.
    config::set_default("kimi-coding", "k3");
    let cfg = config::load_config();
    assert_eq!(cfg.default_provider.as_deref(), Some("kimi-coding"));
    assert_eq!(cfg.default_model.as_deref(), Some("k3"));

    // Factory routing: anthropic-protocol provider with a key → ok, named by id.
    let client = create_client("kimi-coding", "k3", None).unwrap();
    assert_eq!(client.name(), "kimi-coding");
    // Unknown provider → error with the expected message.
    let err = create_client("nope", "m", None).err().unwrap();
    assert!(matches!(err, LlmError::UnknownProvider(_)));
    assert_eq!(err.to_string(), "Unknown provider: nope");
    // Missing key → MissingKey error with the expected message.
    let err = create_client("anthropic", "claude-3-5-sonnet-latest", None)
        .err()
        .unwrap();
    assert!(matches!(err, LlmError::MissingKey(_)));
    assert_eq!(
        err.to_string(),
        "No API key for provider \"anthropic\". Run /models to set one."
    );
    // Explicit key arg beats config/env.
    let client = create_client("anthropic", "claude-3-5-sonnet-latest", Some("sk-x")).unwrap();
    assert_eq!(client.name(), "anthropic");
    // Fake needs no key.
    let client = create_client("fake", "fake-1", None).unwrap();
    assert_eq!(client.name(), "fake");

    // statusLine config round-trip.
    assert!(config::get_status_line().is_none());
    config::set_status_line("echo hi");
    assert_eq!(config::get_status_line().as_deref(), Some("echo hi"));
    config::set_status_line("off");
    assert_eq!(config::get_status_line().as_deref(), Some("off"));
    config::set_status_line(""); // empty clears
    assert!(config::get_status_line().is_none());

    // Restore environment.
    unsafe {
        match saved_kimi {
            Some(v) => std::env::set_var("KIMI_API_KEY", v),
            None => std::env::remove_var("KIMI_API_KEY"),
        }
        match saved_anthropic {
            Some(v) => std::env::set_var("ANTHROPIC_API_KEY", v),
            None => std::env::remove_var("ANTHROPIC_API_KEY"),
        }
        match saved_cfg {
            Some(v) => std::env::set_var("FOCKETCODE_CONFIG_DIR", v),
            None => std::env::remove_var("FOCKETCODE_CONFIG_DIR"),
        }
    }
}

/// Fake client drives the loop offline (port of the "fake needs no key" test
/// plus a behavioral check of the keyword-driven tool turns).
#[tokio::test]
async fn fake_client_behaviour() {
    use focketcode_rs::types::{CompleteRequest, ContentBlock, Message};

    let client = create_client("fake", "fake-1", None).unwrap();
    let req = CompleteRequest {
        system: "s".into(),
        messages: vec![Message::user_text("please list the files")],
        tools: vec![],
        max_tokens: None,
        signal: None,
    };
    let deltas = std::sync::Mutex::new(vec![]);
    let turn = client
        .complete(&req, &|d| deltas.lock().unwrap().push(format!("{d:?}")))
        .await
        .unwrap();
    assert_eq!(turn.stop_reason, "tool_use");
    assert!(turn.content.iter().any(|b| matches!(
        b,
        ContentBlock::ToolUse { name, .. } if name == "ls"
    )));

    // With a tool_result present → summary turn.
    let req2 = CompleteRequest {
        messages: vec![Message {
            role: "user".into(),
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "x".into(),
                content: "file-a\nfile-b".into(),
                is_error: None,
            }],
        }],
        ..req
    };
    let turn2 = client.complete(&req2, &|_| {}).await.unwrap();
    assert_eq!(turn2.stop_reason, "end_turn");
    let text = turn2.content[0].as_text().unwrap();
    assert!(text.contains("Here's what I found:"));
    assert!(text.contains("file-a"));
}
