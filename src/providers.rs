//! Provider registry — focketcode's catalog of LLM providers, modeled on
//! opencode's design: a small number of *protocols* (OpenAI-compatible vs.
//! Anthropic-messages) + per-provider *profiles* (`{ baseURL, auth, headers }`)
//! and a model list.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// The wire protocol a provider speaks — selects the client implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    OpenAi,
    Anthropic,
    Fake,
}

/// How the API key is sent on the wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthScheme {
    Bearer,
    XApiKey,
}

/// A model offered by a provider.
#[derive(Clone, Debug)]
pub struct ProviderModel {
    pub id: String,
    pub name: String,
    pub context_window: Option<u64>,
    pub max_tokens: Option<u64>,
    /// Whether this model emits reasoning/thinking blocks.
    pub reasoning: bool,
    /// Send `"thinking": {"type": "disabled"}` on the wire (Anthropic-protocol
    /// providers only) to turn off a model's reasoning that would otherwise
    /// default on.
    pub disable_thinking: bool,
}

impl ProviderModel {
    fn new(id: &str, name: &str) -> Self {
        ProviderModel {
            id: id.into(),
            name: name.into(),
            context_window: None,
            max_tokens: None,
            reasoning: false,
            disable_thinking: false,
        }
    }
    fn ctx(mut self, context_window: u64) -> Self {
        self.context_window = Some(context_window);
        self
    }
    fn max(mut self, max_tokens: u64) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
    fn reasoning(mut self) -> Self {
        self.reasoning = true;
        self
    }
    fn disable_thinking(mut self) -> Self {
        self.disable_thinking = true;
        self
    }
}

/// A provider profile: protocol + endpoint + auth + model list.
#[derive(Clone, Debug)]
pub struct ProviderDef {
    /// Stable id, e.g. "zai-coding". Used in CLI flags, config, /models.
    pub id: &'static str,
    /// Human label, e.g. "Z.AI Coding Plan (China)".
    pub display_name: &'static str,
    /// Wire protocol → which client handles it.
    pub protocol: Protocol,
    /// API base URL (no trailing slash).
    pub base_url: &'static str,
    /// Preferred env var for the API key (fallback if not stored in config).
    pub api_key_env: &'static str,
    /// How to send the key. OpenAI-compatible → Bearer; Anthropic → x-api-key.
    pub auth_scheme: AuthScheme,
    /// Extra request headers (e.g. Kimi's required User-Agent).
    pub headers: &'static [(&'static str, &'static str)],
    /// Models this provider serves (static catalog).
    pub models: Vec<ProviderModel>,
}

fn build_providers() -> Vec<ProviderDef> {
    vec![
        ProviderDef {
            id: "fake",
            display_name: "Fake (offline, no API key)",
            protocol: Protocol::Fake,
            base_url: "",
            api_key_env: "",
            auth_scheme: AuthScheme::Bearer,
            headers: &[],
            models: vec![ProviderModel::new(
                "fake-1",
                "Fake-1 (drives the real tool loop)",
            )],
        },
        ProviderDef {
            id: "anthropic",
            display_name: "Anthropic (Claude)",
            protocol: Protocol::Anthropic,
            base_url: "https://api.anthropic.com",
            api_key_env: "ANTHROPIC_API_KEY",
            auth_scheme: AuthScheme::XApiKey,
            headers: &[],
            models: vec![
                ProviderModel::new("claude-3-5-sonnet-latest", "Claude 3.5 Sonnet"),
                ProviderModel::new("claude-sonnet-4-5", "Claude Sonnet 4.5"),
                ProviderModel::new("claude-opus-4-1", "Claude Opus 4.1"),
            ],
        },
        ProviderDef {
            id: "zai-coding",
            display_name: "Z.AI Coding Plan (China)",
            protocol: Protocol::OpenAi,
            base_url: "https://open.bigmodel.cn/api/coding/paas/v4",
            api_key_env: "ZAI_CODING_CN_API_KEY",
            auth_scheme: AuthScheme::Bearer,
            headers: &[],
            // GLM's chain-of-thought shares the `max_tokens` output budget and
            // runs for minutes on complex tasks, starving the actual answer
            // (turns end with no content). Disable it (Zhipu honors
            // `thinking: {type: disabled}`) so these coding models emit code
            // directly — reasoning then costs no budget and never enters context.
            models: vec![
                ProviderModel::new("glm-4.7", "GLM-4.7")
                    .ctx(204800)
                    .max(131072)
                    .disable_thinking(),
                ProviderModel::new("glm-5.1", "GLM-5.1")
                    .ctx(200000)
                    .max(131072)
                    .disable_thinking(),
                ProviderModel::new("glm-5.2", "GLM-5.2")
                    .ctx(1000000)
                    .max(131072)
                    .disable_thinking(),
                ProviderModel::new("glm-4.5-air", "GLM-4.5 Air")
                    .ctx(131072)
                    .max(98304)
                    .disable_thinking(),
            ],
        },
        ProviderDef {
            id: "kimi-coding",
            display_name: "Kimi For Coding",
            protocol: Protocol::Anthropic,
            base_url: "https://api.kimi.com/coding",
            api_key_env: "KIMI_API_KEY",
            auth_scheme: AuthScheme::XApiKey,
            // Kimi's coding endpoint requires this exact User-Agent (per the
            // reference harness model catalog). Folded into every request.
            headers: &[("User-Agent", "KimiCLI/1.5")],
            models: vec![
                // K3: 1M-token context. Thinking defaults on, but the endpoint
                // honors `"thinking": {"type": "disabled"}` (confirmed via
                // dojo/kimi-sandbox/reasoning-bench.js), so turn it off rather
                // than budget around it — a request-time reasoning tax coding
                // turns don't need.
                ProviderModel::new("k3", "Kimi K3")
                    .ctx(1048576)
                    .max(32768)
                    .disable_thinking(),
                ProviderModel::new("k2p7", "Kimi K2.7 Code")
                    .ctx(262144)
                    .max(32768),
                ProviderModel::new("kimi-for-coding", "Kimi For Coding")
                    .ctx(262144)
                    .max(32768)
                    .reasoning(),
            ],
        },
        ProviderDef {
            id: "minimax",
            display_name: "MiniMax Coding Plan",
            protocol: Protocol::Anthropic,
            base_url: "https://api.minimax.io/anthropic",
            api_key_env: "MINIMAX_API_KEY",
            auth_scheme: AuthScheme::XApiKey,
            headers: &[],
            models: vec![
                ProviderModel::new("MiniMax-M3", "MiniMax-M3")
                    .ctx(204800)
                    .max(131072),
                ProviderModel::new("MiniMax-M2.7", "MiniMax-M2.7")
                    .ctx(204800)
                    .max(131072),
                ProviderModel::new("MiniMax-M2.7-highspeed", "MiniMax-M2.7 Highspeed")
                    .ctx(204800)
                    .max(131072),
            ],
        },
    ]
}

/// The built-in catalog (live-fetched models are merged in via the cache in
/// `model_listing`; `provider_models()` returns the union).
pub fn providers() -> &'static [ProviderDef] {
    static PROVIDERS: OnceLock<Vec<ProviderDef>> = OnceLock::new();
    PROVIDERS.get_or_init(build_providers)
}

/// Look up a provider by id.
pub fn get_provider(id: &str) -> Option<&'static ProviderDef> {
    providers().iter().find(|p| p.id == id)
}

/// The default model id for a provider (its first listed model).
pub fn default_model(provider: &ProviderDef) -> String {
    provider
        .models
        .first()
        .map(|m| m.id.clone())
        .unwrap_or_default()
}

/// Merged model lists registered by live /models fetches (provider id → models).
static LIVE_MODELS: OnceLock<Mutex<HashMap<String, Vec<ProviderModel>>>> = OnceLock::new();

fn live_models() -> &'static Mutex<HashMap<String, Vec<ProviderModel>>> {
    LIVE_MODELS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register a merged (static + fetched) model list for a provider.
pub fn register_models(provider_id: &str, models: Vec<ProviderModel>) {
    live_models()
        .lock()
        .unwrap()
        .insert(provider_id.to_string(), models);
}

/// The effective model list for a provider: the live-merged list when a
/// /models fetch registered one, else the static catalog.
pub fn provider_models(provider: &ProviderDef) -> Vec<ProviderModel> {
    if let Some(m) = live_models().lock().unwrap().get(provider.id) {
        return m.clone();
    }
    provider.models.clone()
}

/// Find a model on a provider by id (checks the merged list).
pub fn find_model(provider: &ProviderDef, model_id: &str) -> Option<ProviderModel> {
    provider_models(provider)
        .into_iter()
        .find(|m| m.id == model_id)
}
