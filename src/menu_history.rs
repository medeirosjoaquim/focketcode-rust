//! Recent-command history for the `/` menu.
//!
//! A tiny most-recently-used list of slash-command keys (e.g. "models",
//! "skill:mypr-review"), persisted to ~/.focketcode/menu-history.json.
//! All operations are best-effort: any IO failure is swallowed.

use crate::config::get_config_dir;

/// How many keys to persist.
const CAP: usize = 16;

fn file() -> std::path::PathBuf {
    get_config_dir().join("menu-history.json")
}

/// Read the recent-command keys, most-recent-first. Never fails.
pub fn load_recent_commands() -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(file()) else {
        return vec![];
    };
    let Ok(parsed) = serde_json::from_str::<Vec<String>>(&raw) else {
        return vec![];
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for x in parsed {
        if !x.is_empty() && seen.insert(x.clone()) {
            out.push(x);
        }
    }
    out
}

/// Promote a command key to the front of the recent list (deduped, capped).
/// Never fails — a read-only filesystem must not break the REPL.
pub fn record_recent_command(name: Option<&str>) {
    let Some(key) = name.map(str::trim).filter(|k| !k.is_empty()) else {
        return;
    };
    let mut cur: Vec<String> = load_recent_commands()
        .into_iter()
        .filter(|x| x != key)
        .collect();
    cur.insert(0, key.to_string());
    cur.truncate(CAP);
    let _ = std::fs::create_dir_all(get_config_dir());
    let json = serde_json::to_string_pretty(&cur).unwrap_or_default() + "\n";
    let _ = std::fs::write(file(), json);
}
