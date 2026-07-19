//! Slash-menu tests: ranking tiers + MRU ordering, the scroll window, and
//! ANSI-aware width/truncation helpers. The interactive loop itself needs a
//! pty (smoke-tested via `script`); everything testable is pure.

use focketcode_rs::slash_menu::{
    SlashItem, rank_items, truncate_visible, visible_width, window_start,
};

fn item(token: &str, desc: &str) -> SlashItem {
    SlashItem {
        token: token.into(),
        desc: desc.into(),
    }
}

fn items() -> Vec<SlashItem> {
    vec![
        item("/clear", "clear the transcript"),
        item("/exit", "alias for /quit"),
        item("/help", "show commands"),
        item("/model", "alias for /models"),
        item("/models", "pick a provider + model"),
        item("/quit", "exit"),
        item("/save", "save the session [name]"),
        item("/sessions", "list + switch to a past session"),
        item("/skill:brutal-review", "review code brutally"),
        item("/skill:diagnose", "diagnose a problem"),
        item("/status", "show active model + config"),
        item("/statusline", "set/show the status line"),
    ]
}

fn tokens(items: &[SlashItem], idxs: &[usize]) -> Vec<String> {
    idxs.iter().map(|&i| items[i].token.clone()).collect()
}

#[test]
fn empty_query_lists_all_alphabetically_without_recents() {
    let its = items();
    let out = rank_items(&its, "", &[]);
    assert_eq!(out.len(), its.len());
    // Caller's (sorted) order is preserved.
    assert_eq!(
        tokens(&its, &out),
        its.iter().map(|i| i.token.clone()).collect::<Vec<_>>()
    );
}

#[test]
fn empty_query_puts_recents_first_in_mru_order() {
    let its = items();
    let recents = vec!["status".to_string(), "clear".to_string()];
    let out = rank_items(&its, "", &recents);
    assert_eq!(tokens(&its, &out[..2]), vec!["/status", "/clear"]);
    // The rest keeps alphabetical order, without duplicates.
    let rest = tokens(&its, &out[2..]);
    assert!(!rest.contains(&"/status".to_string()));
    assert!(!rest.contains(&"/clear".to_string()));
    assert_eq!(rest[0], "/exit");
}

#[test]
fn unknown_recents_are_ignored() {
    let its = items();
    let recents = vec!["no-such-command".to_string()];
    let out = rank_items(&its, "", &recents);
    assert_eq!(out.len(), its.len());
}

#[test]
fn exact_beats_prefix_beats_substring() {
    let its = items();
    // "model" is an exact match for /model, a prefix of /models — and a
    // description-substring for /status ("active model + config").
    let out = rank_items(&its, "model", &[]);
    assert_eq!(tokens(&its, &out), vec!["/model", "/models", "/status"]);
    // "stat" is a pure prefix of /status and /statusline.
    let out = rank_items(&its, "stat", &[]);
    assert_eq!(tokens(&its, &out), vec!["/status", "/statusline"]);
    // "skill" — exact-less prefix of both skills (plus /skills if present).
    let out = rank_items(&its, "skill:b", &[]);
    assert_eq!(tokens(&its, &out), vec!["/skill:brutal-review"]);
}

#[test]
fn description_substring_matches_last() {
    let its = items();
    let out = rank_items(&its, "provider", &[]);
    assert_eq!(tokens(&its, &out), vec!["/models"]);
    let out = rank_items(&its, "session", &[]);
    // "/sessions" matches by token substring (tier 2), "/save" only by
    // description (tier 3).
    assert_eq!(tokens(&its, &out), vec!["/sessions", "/save"]);
}

#[test]
fn matching_is_case_insensitive() {
    let its = items();
    assert_eq!(
        tokens(&its, &rank_items(&its, "MODEL", &[])),
        vec!["/model", "/models", "/status"]
    );
}

#[test]
fn no_match_yields_empty() {
    let its = items();
    assert!(rank_items(&its, "zzz", &[]).is_empty());
    assert!(rank_items(&its, "/etc/ho", &[]).is_empty());
}

#[test]
fn window_keeps_selection_visible() {
    assert_eq!(window_start(0, 10, 6), 0);
    assert_eq!(window_start(3, 10, 6), 0);
    assert_eq!(window_start(4, 10, 6), 1);
    assert_eq!(window_start(9, 10, 6), 4); // clamped to len - vis
    assert_eq!(window_start(2, 3, 6), 0); // shorter than the window
}

#[test]
fn ansi_aware_width_and_truncation() {
    assert_eq!(visible_width("\x1b[36m❯\x1b[0m "), 2);
    assert_eq!(visible_width("plain"), 5);
    let t = truncate_visible("\x1b[36mabcdef\x1b[0m", 3);
    assert_eq!(visible_width(&t), 3);
    assert!(t.ends_with("\x1b[0m"), "truncated styled text must reset: {t:?}");
    assert_eq!(truncate_visible("abcdef", 3), "abc");
}
