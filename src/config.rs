//! Credential + preference storage. Mirrors pi's `auth.json` pattern: a JSON
//! file at `~/.focketcode/config.json` with mode 0600, holding per-provider API
//! keys and the default provider/model. API keys resolve in this order:
//!
//!   1. stored config key (set interactively via /models)
//!   2. the provider's `apiKeyEnv` environment variable
//!
//! Never log or print stored keys. The file is created with restrictive perms.

use crate::providers::get_provider;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// The focketcode home dir (config, keys, sessions, skills). Honours
/// FOCKETCODE_CONFIG_DIR lazily (tests, nested runs).
pub fn get_config_dir() -> PathBuf {
    if let Ok(d) = std::env::var("FOCKETCODE_CONFIG_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".focketcode")
}

fn config_file() -> PathBuf {
    get_config_dir().join("config.json")
}

/// Path to the config file (for /status display). Resolved lazily.
pub fn get_config_path() -> PathBuf {
    config_file()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FocketcodeConfig {
    /// providerId → API key.
    pub keys: HashMap<String, String>,
    /// Last-selected provider/model, used as the startup default.
    #[serde(rename = "defaultProvider", skip_serializing_if = "Option::is_none")]
    pub default_provider: Option<String>,
    #[serde(rename = "defaultModel", skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// A shell command whose stdout is rendered as the status line above each
    /// prompt (receives JSON context on stdin). "off" disables it; "default"
    /// forces the built-in line. See statusline.rs.
    #[serde(rename = "statusLine", skip_serializing_if = "Option::is_none")]
    pub status_line: Option<String>,
}

/// Load config, or return an empty shape if none exists / any error.
pub fn load_config() -> FocketcodeConfig {
    let file = config_file();
    let Ok(raw) = std::fs::read_to_string(&file) else {
        return FocketcodeConfig::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

/// Persist config (mkdir -p, mode 0600).
pub fn save_config(cfg: &FocketcodeConfig) {
    let dir = get_config_dir();
    let _ = std::fs::create_dir_all(&dir);
    let file = config_file();
    let mut json = serde_json::to_string_pretty(cfg).unwrap_or_else(|_| "{}".into());
    json.push('\n');
    if std::fs::write(&file, json).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600));
        }
    }
}

/// Resolve the API key for a provider: stored config key wins, else the env
/// var. Returns None if neither is set.
pub fn resolve_key(provider_id: &str) -> Option<String> {
    let cfg = load_config();
    if let Some(k) = cfg.keys.get(provider_id) {
        if !k.is_empty() {
            return Some(k.clone());
        }
    }
    let provider = get_provider(provider_id)?;
    if !provider.api_key_env.is_empty() {
        if let Ok(env) = std::env::var(provider.api_key_env) {
            if !env.is_empty() {
                return Some(env);
            }
        }
    }
    None
}

/// Store (or overwrite) a provider's key and persist.
pub fn set_key(provider_id: &str, key: &str) {
    let mut cfg = load_config();
    cfg.keys
        .insert(provider_id.to_string(), key.trim().to_string());
    save_config(&cfg);
}

/// Forget a provider's stored key.
#[allow(dead_code)]
pub fn clear_key(provider_id: &str) {
    let mut cfg = load_config();
    cfg.keys.remove(provider_id);
    save_config(&cfg);
}

/// Remember the last selection so the next session starts on the same model.
pub fn set_default(provider_id: &str, model_id: &str) {
    let mut cfg = load_config();
    cfg.default_provider = Some(provider_id.to_string());
    cfg.default_model = Some(model_id.to_string());
    save_config(&cfg);
}

/// Set the status-line command. "off" is stored verbatim so it's distinct from
/// "unset" (which falls back to the built-in default). Only a truly empty value
/// clears the setting entirely.
pub fn set_status_line(command: &str) {
    let mut cfg = load_config();
    let v = command.trim();
    if v.is_empty() {
        cfg.status_line = None;
    } else {
        cfg.status_line = Some(v.to_string());
    }
    save_config(&cfg);
}

/// The configured status-line command, or None when unset.
pub fn get_status_line() -> Option<String> {
    load_config().status_line
}

/// Does this provider have a usable key (stored or env)?
pub fn has_key(provider_id: &str) -> bool {
    resolve_key(provider_id).is_some()
}
