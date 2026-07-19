//! Slash-command Tab completion: the pure matcher behind the rustyline
//! helper. Candidates are the same vocabulary the dispatcher resolves
//! (builtins + skill:<name>), so completion never suggests an unknown command.

use focketcode_rs::cli::slash_completions;

fn candidates() -> Vec<String> {
    let mut v: Vec<String> = [
        "/help", "/models", "/model", "/status", "/statusline", "/tools", "/skills", "/skill",
        "/sessions", "/clear", "/save", "/tasks", "/quit", "/exit", "/skill:brutal-review",
        "/skill:diagnose",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    v.sort();
    v
}

#[test]
fn completes_builtin_prefix() {
    let (start, matches) = slash_completions(&candidates(), "/mod", 4);
    assert_eq!(start, 0);
    assert_eq!(matches, vec!["/model", "/models"]);
}

#[test]
fn lone_slash_lists_everything() {
    let (start, matches) = slash_completions(&candidates(), "/", 1);
    assert_eq!(start, 0);
    assert_eq!(matches.len(), candidates().len());
}

#[test]
fn completes_skill_names() {
    let (start, matches) = slash_completions(&candidates(), "/skill:b", 8);
    assert_eq!(start, 0);
    assert_eq!(matches, vec!["/skill:brutal-review"]);
}

#[test]
fn completes_mid_sentence_tokens() {
    // Mid-sentence commands resolve at dispatch time, so they complete too.
    let line = "please run /sta for me";
    let pos = 14; // right after "/sta"
    let (start, matches) = slash_completions(&candidates(), line, pos);
    assert_eq!(start, 11);
    assert_eq!(matches, vec!["/status", "/statusline"]);
}

#[test]
fn non_slash_tokens_complete_nothing() {
    let (start, matches) = slash_completions(&candidates(), "hello wor", 9);
    assert_eq!(matches.len(), 0);
    assert_eq!(start, 9, "no replacement range for plain text");
}

#[test]
fn unknown_prefix_completes_nothing() {
    // e.g. a path like /etc/ho — never swallows path-like tokens.
    let (_start, matches) = slash_completions(&candidates(), "/etc/ho", 7);
    assert!(matches.is_empty());
}

#[test]
fn cursor_mid_token_uses_token_start() {
    // Cursor inside "/mo|dels": completion range still starts at the token.
    let (start, matches) = slash_completions(&candidates(), "/models", 3);
    assert_eq!(start, 0);
    assert!(matches.contains(&"/models".to_string()));
}
