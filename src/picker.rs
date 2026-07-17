//! Interactive model picker — the `/models` flow. Renders the provider catalog,
//! reads a selection from the shared line reader, and if the chosen provider
//! has no key (config or env), prompts for one and saves it.

use crate::config::{has_key, resolve_key, set_default, set_key};
use crate::model_listing::fetch_provider_models;
use crate::providers::{Protocol, get_provider, providers};
use std::future::Future;
use std::io::Write;

pub struct PickerResult {
    pub provider: String,
    pub model: String,
}

/* ANSI helpers (local, like the TS picker). */
fn b(s: &str) -> String {
    format!("\x1b[1m{s}\x1b[0m")
}
fn dim(s: &str) -> String {
    format!("\x1b[2m{s}\x1b[0m")
}
fn green(s: &str) -> String {
    format!("\x1b[32m{s}\x1b[0m")
}
fn yellow(s: &str) -> String {
    format!("\x1b[33m{s}\x1b[0m")
}
fn cyan(s: &str) -> String {
    format!("\x1b[36m{s}\x1b[0m")
}

fn out(s: &str) {
    let mut o = std::io::stdout().lock();
    let _ = o.write_all(s.as_bytes());
    let _ = o.flush();
}

/// Show the catalog and resolve a selection + key. None = user cancelled.
/// `next_line` / `read_secret` are the REPL's shared input seams.
pub async fn pick_model<N, NS, S, SS>(
    next_line: N,
    read_secret: S,
    current: Option<(&str, &str)>,
) -> Option<PickerResult>
where
    N: Fn() -> NS,
    NS: Future<Output = Option<String>>,
    S: Fn(String) -> SS,
    SS: Future<Output = String>,
{
    // 1. pick a provider
    out(&format!("\n{} — choose a provider:\n", b("Models")));
    for (i, p) in providers().iter().enumerate() {
        let tag = if p.protocol == Protocol::Fake {
            dim("(offline)")
        } else if has_key(p.id) {
            green("✓ key set")
        } else {
            yellow("no key")
        };
        let here = if current.map(|(cp, _)| cp) == Some(p.id) {
            cyan("← current")
        } else {
            String::new()
        };
        out(&format!(
            "  {}. {} {} {} {}\n",
            i + 1,
            p.display_name,
            dim(&format!("[{}]", p.id)),
            tag,
            here
        ));
    }
    out(&dim("  Enter number, provider id, or blank to cancel: "));

    let p_ans = next_line().await.unwrap_or_default().trim().to_string();
    if p_ans.is_empty() {
        return None;
    }
    let provider = if p_ans.chars().all(|c| c.is_ascii_digit()) && !p_ans.is_empty() {
        let n: usize = p_ans.parse().ok()?;
        providers().get(n.saturating_sub(1))
    } else {
        get_provider(&p_ans)
    };
    let Some(provider) = provider else {
        out(&format!("  {} {p_ans}\n", yellow("No such provider:")));
        return None;
    };

    // 2. resolve the key FIRST (prompt + save if missing) — needed for the
    //    live model list fetch below.
    if provider.protocol != Protocol::Fake && resolve_key(provider.id).is_none() {
        let env_hint = if provider.api_key_env.is_empty() {
            String::new()
        } else {
            dim(&format!(" (env: {})", provider.api_key_env))
        };
        out(&format!(
            "\n  {} needs an API key.{env_hint}\n",
            b(provider.display_name)
        ));
        let key = read_secret(format!(
            "  Paste your API key (input {}): ",
            yellow("hidden")
        ))
        .await;
        if key.trim().is_empty() {
            out(&format!(
                "  {}\n",
                yellow("No key entered — keeping current model.")
            ));
            return None;
        }
        set_key(provider.id, key.trim());
        out(&format!("  {} Key saved to config.\n", green("✓")));
    }

    // 3. fetch the provider's live model list and merge with the static catalog.
    let mut models = crate::providers::provider_models(provider);
    if provider.protocol != Protocol::Fake {
        let static_count = models.len();
        out(&format!("  {}", dim("Fetching available models…")));
        let fetched = fetch_provider_models(provider).await;
        // Clear the "Fetching…" line, then report the outcome on a fresh line.
        out("\r\x1b[K");
        if let Some(fetched) = fetched {
            let discovered = fetched.len().saturating_sub(static_count);
            models = fetched;
            if discovered > 0 {
                out(&format!(
                    "  {}\n",
                    dim(&format!(
                        "(live: {} models, {discovered} new)",
                        models.len()
                    ))
                ));
            }
        } else {
            out(&format!(
                "  {}\n",
                yellow("(couldn't reach /models — showing known list)")
            ));
        }
    }

    // 4. pick a model from the (now possibly-extended) list.
    let mut chosen_model = models.first()?.id.clone();
    if models.len() > 1 {
        out(&format!("\n{} — models:\n", b(provider.display_name)));
        for (i, m) in models.iter().enumerate() {
            let win = m
                .context_window
                .map(|w| dim(&format!(" ({}k ctx)", w / 1024)))
                .unwrap_or_default();
            let reason = if m.reasoning {
                dim(" ✶reasoning")
            } else {
                String::new()
            };
            let here = if current == Some((provider.id, m.id.as_str())) {
                cyan("← current")
            } else {
                String::new()
            };
            out(&format!(
                "  {}. {} {}{}{} {}\n",
                i + 1,
                m.name,
                dim(&format!("[{}]", m.id)),
                win,
                reason,
                here
            ));
        }
        out(&dim("  Enter number, model id, or blank for default: "));
        let m_ans = next_line().await.unwrap_or_default().trim().to_string();
        if !m_ans.is_empty() {
            let found = if m_ans.chars().all(|c| c.is_ascii_digit()) {
                m_ans.parse::<usize>().ok().and_then(|n| models.get(n - 1))
            } else {
                models.iter().find(|m| m.id == m_ans)
            };
            let Some(found) = found else {
                out(&format!("  {} {m_ans}\n", yellow("No such model:")));
                return None;
            };
            chosen_model = found.id.clone();
        }
    }

    set_default(provider.id, &chosen_model);
    out(&format!(
        "  {} Switched to {} / {chosen_model}.\n",
        green("✓"),
        b(provider.display_name)
    ));
    Some(PickerResult {
        provider: provider.id.to_string(),
        model: chosen_model,
    })
}
