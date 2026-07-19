//! Live model-list fetching for `/models`.
//!
//! Each real provider exposes a list-models endpoint; this hits it, merges the
//! result with the curated static catalog in `providers.rs`, and registers the
//! union back onto the provider so the rest of the harness (validation, system
//! prompt, picker) sees the same set. Static entries are kept (they carry
//! curated metadata) and come first; newly-discovered ids are appended
//! alphabetically.
//!
//!   - OpenAI-compatible: `GET {baseURL}/models` → `{data:[{id,…}]}`
//!   - Anthropic-compat:  `GET {baseURL}/v1/models` (x-api-key + version),
//!                        paginated via `has_more`/`last_id`
//!
//! Best-effort: any network/parse failure returns None and the caller falls
//! back to the static catalog. A short session cache avoids re-fetching.

use crate::config::resolve_key;
use crate::providers::{
    AuthScheme, Protocol, ProviderDef, ProviderModel, provider_models, register_models,
};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Cache TTL — a manual `/models` re-open within this window reuses the list.
const TTL: Duration = Duration::from_secs(60);
/// Per-request network budget so a hung endpoint can't block the picker.
const TIMEOUT: Duration = Duration::from_secs(8);
/// Safety cap on Anthropic pagination loops.
const MAX_PAGES: usize = 10;

struct CacheEntry {
    at: Instant,
    models: Vec<ProviderModel>,
}

static CACHE: OnceLock<Mutex<HashMap<String, CacheEntry>>> = OnceLock::new();

fn cache() -> &'static Mutex<HashMap<String, CacheEntry>> {
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Resolve a provider's key (config → registry env → provider env fallback).
fn key_for(provider: &ProviderDef) -> Option<String> {
    resolve_key(provider.id).or_else(|| {
        if provider.api_key_env.is_empty() {
            None
        } else {
            std::env::var(provider.api_key_env)
                .ok()
                .filter(|k| !k.is_empty())
        }
    })
}

/// Fetch a provider's live model list (cached for TTL). Returns None on any
/// failure or for the offline fake provider. The returned list is already
/// merged with the static catalog and registered onto the provider.
pub async fn fetch_provider_models(provider: &ProviderDef) -> Option<Vec<ProviderModel>> {
    if provider.protocol == Protocol::Fake {
        return None;
    }
    let api_key = key_for(provider)?;

    if let Some(entry) = cache().lock().unwrap().get(provider.id) {
        if entry.at.elapsed() < TTL {
            return Some(entry.models.clone());
        }
    }

    let fetched = match provider.protocol {
        Protocol::OpenAi => fetch_openai_models(provider, &api_key).await,
        _ => fetch_anthropic_models(provider, &api_key).await,
    }
    .ok()?;
    if fetched.is_empty() {
        return None;
    }

    let merged = merge_models(provider, fetched);
    register_models(provider.id, merged.clone());
    cache().lock().unwrap().insert(
        provider.id.to_string(),
        CacheEntry {
            at: Instant::now(),
            models: merged.clone(),
        },
    );
    Some(merged)
}

/// Drop the cached list for a provider (used by the picker's "refresh").
#[allow(dead_code)]
pub fn bust_model_cache(provider_id: &str) {
    cache().lock().unwrap().remove(provider_id);
}

/* ------------------------------ fetchers ------------------------------ */

fn http() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(TIMEOUT)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// `GET {baseURL}/models` for OpenAI-compatible providers.
async fn fetch_openai_models(
    provider: &ProviderDef,
    api_key: &str,
) -> Result<Vec<(String, String)>, String> {
    let url = format!("{}/models", provider.base_url.trim_end_matches('/'));
    let mut rb = http().get(&url).header("accept", "application/json");
    rb = match provider.auth_scheme {
        AuthScheme::XApiKey => rb.header("x-api-key", api_key),
        AuthScheme::Bearer => rb.header("authorization", format!("Bearer {api_key}")),
    };
    for (k, v) in provider.headers {
        rb = rb.header(*k, *v);
    }
    let resp = rb.send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status().as_u16()));
    }
    let json: Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json
        .get("data")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|m| m.get("id").and_then(Value::as_str))
        .map(|id| (id.trim().to_string(), id.to_string()))
        .filter(|(id, _)| !id.is_empty())
        .collect())
}

/// `GET {baseURL}/v1/models` for Anthropic-compatible providers, following pages.
async fn fetch_anthropic_models(
    provider: &ProviderDef,
    api_key: &str,
) -> Result<Vec<(String, String)>, String> {
    let base = format!("{}/v1/models", provider.base_url.trim_end_matches('/'));
    let mut out: Vec<(String, String)> = vec![];
    let mut after: Option<String> = None;
    for _ in 0..MAX_PAGES {
        let url = match &after {
            Some(a) => format!("{base}?limit=100&after_id={}", urlencoding(a)),
            None => format!("{base}?limit=100"),
        };
        let mut rb = http()
            .get(&url)
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .header("accept", "application/json");
        for (k, v) in provider.headers {
            rb = rb.header(*k, *v);
        }
        let resp = rb.send().await.map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status().as_u16()));
        }
        let json: Value = resp.json().await.map_err(|e| e.to_string())?;
        for m in json
            .get("data")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
        {
            let id = m
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if !id.is_empty() {
                let name = m
                    .get("display_name")
                    .and_then(Value::as_str)
                    .unwrap_or(&id)
                    .to_string();
                out.push((id, name));
            }
        }
        let has_more = json
            .get("has_more")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let last_id = json
            .get("last_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        if !has_more || last_id.is_none() {
            break;
        }
        after = last_id;
    }
    Ok(out)
}

fn urlencoding(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/* ------------------------------- merge -------------------------------- */

/// Merge fetched ids with the provider's static catalog. Static models are
/// kept verbatim (curated metadata) and ordered first; fetched ids not in the
/// static list are appended alphabetically as minimal entries.
fn merge_models(provider: &ProviderDef, fetched: Vec<(String, String)>) -> Vec<ProviderModel> {
    let static_models = provider.models.clone();
    let static_ids: std::collections::HashSet<&str> =
        static_models.iter().map(|m| m.id.as_str()).collect();
    let mut extras: Vec<ProviderModel> = fetched
        .into_iter()
        .filter(|(id, _)| !static_ids.contains(id.as_str()))
        .map(|(id, name)| ProviderModel {
            name: if name.is_empty() || name == id {
                id.clone()
            } else {
                name
            },
            id,
            context_window: None,
            max_tokens: None,
            reasoning: false,
            disable_thinking: false,
        })
        .collect();
    extras.sort_by(|a, b| a.id.cmp(&b.id));
    static_models.into_iter().chain(extras).collect()
}

/// The current merged list (static + any live-registered models).
#[allow(dead_code)]
pub fn current_models(provider: &ProviderDef) -> Vec<ProviderModel> {
    provider_models(provider)
}
