//! focketcode CLI — interactive REPL + print mode.
//!
//! ```text
//!   focket                                 # interactive (default)
//!   focket -p "list the files"             # print mode (one turn, then exit)
//!   cat README.md | focket -p "summarize"
//!   focket --provider fake                 # offline (no API key) demo
//!   focket --ask                           # confirm each tool call (HITL)
//!   focket --continue                      # resume last session
//! ```

use crate::config::{get_config_path, get_status_line, has_key, load_config, set_status_line};
use crate::flow::{ConfirmFn, FlowEvent};
use crate::harness::{Harness, HarnessError, last_session_id, load_session};
use crate::keys::{KeyWatcher, new_suspend_flag, take_injection};
use crate::menu_history::record_recent_command;
use crate::picker::pick_model;
use crate::providers::get_provider;
use crate::render::terminal_renderer;
use crate::sessions::{
    append_messages, list_sessions, load_transcript, most_recent_session, new_session_id,
    session_file_path,
};
use crate::skills::{SkillMatch, find_skill, read_skill_body};
use crate::statusline::{StatusLineCtx, compute_status_line};
use crate::tasks::format_task_list;
use crate::types::HarnessOptions;
use crate::version::VERSION;
use std::io::Write as IoWrite;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// REPL output. Routes through the pinned layout (falls back to a plain
/// stdout write when the layout is inactive) so every message — banner,
/// command results, errors — lands in the scroll region instead of
/// clobbering the pinned status/prompt rows.
fn out(s: &str) {
    crate::layout::output(s);
}

fn err_out(s: &str) {
    let mut o = std::io::stderr().lock();
    let _ = o.write_all(s.as_bytes());
    let _ = o.flush();
}

/* ------------------------------ args ------------------------------------ */

/// Decide the startup provider: last-selected default from config if its key
/// is still available, else Anthropic if its key is set, else the offline fake
/// so the harness always starts (and /models can connect a real one).
fn resolve_startup_provider() -> String {
    let cfg = load_config();
    if let Some(dp) = &cfg.default_provider {
        if let Some(p) = get_provider(dp) {
            if p.protocol == crate::providers::Protocol::Fake || has_key(p.id) {
                return p.id.to_string();
            }
        }
    }
    if has_key("anthropic") {
        return "anthropic".to_string();
    }
    "fake".to_string()
}

struct ParsedArgs {
    opts: HarnessOptions,
    positional: Vec<String>,
    print: bool,
    continue_session: bool,
    ask: bool,
    name: Option<String>,
}

fn parse_args(argv: &[String]) -> ParsedArgs {
    let mut opts = HarnessOptions {
        provider: resolve_startup_provider(),
        model: None,
        max_tool_rounds: 25,
        ask: false,
        tools: None,
        client_override: None,
    };
    let mut positional: Vec<String> = vec![];
    let mut print = false;
    let mut continue_session = false;
    let mut ask = false;
    let mut name: Option<String> = None;

    let mut i = 0;
    while i < argv.len() {
        let a = &argv[i];
        match a.as_str() {
            "-p" | "--print" => print = true,
            "--provider" => {
                i += 1;
                if let Some(v) = argv.get(i) {
                    opts.provider = v.clone();
                }
            }
            "--model" => {
                i += 1;
                opts.model = argv.get(i).cloned();
            }
            "--max-tool-rounds" => {
                i += 1;
                if let Some(v) = argv.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    opts.max_tool_rounds = v;
                }
            }
            "--ask" => {
                ask = true;
                opts.ask = true;
            }
            "-c" | "--continue" => continue_session = true,
            "--name" => {
                i += 1;
                name = argv.get(i).cloned();
            }
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "-V" | "--version" => {
                out(&format!("focketcode {VERSION}\n"));
                std::process::exit(0);
            }
            _ => {
                if let Some(v) = a.strip_prefix("--provider=") {
                    opts.provider = v.to_string();
                } else if let Some(v) = a.strip_prefix("--model=") {
                    opts.model = Some(v.to_string());
                } else {
                    positional.push(a.clone());
                }
            }
        }
        i += 1;
    }
    ParsedArgs {
        opts,
        positional,
        print,
        continue_session,
        ask,
        name,
    }
}

fn print_help() {
    out(&format!(
        r#"
focketcode — a minimal agentic coding harness built on focket-rs.
v{VERSION}

USAGE
  focketcode [options] [messages...]      interactive REPL (default)
  focketcode -p [options] [message]       print mode: one turn, then exit
  cat file | focketcode -p "..."          piped stdin is appended to the prompt

OPTIONS
  -p, --print                Print the final answer and exit.
  --provider <id>            Provider id (zai-coding, kimi-coding, minimax,
                             anthropic, fake). Default: last /models pick, else
                             anthropic if key set, else fake.
  --model <id>               Model id (provider-specific).
  --max-tool-rounds <n>      Hard cap on tool rounds per turn (default 25).
  --ask                      Confirm each tool call before running (HITL).
  -c, --continue             Resume the most recent session for this directory.
                             (Use /sessions in the REPL to pick a past one.)
  --name <name>              Name this session (saved to ~/.focketcode/sessions).
  -V, --version              Print the version and exit.
  -h, --help                 Show this help.

ENVIRONMENT
  <PROVIDER>_API_KEY         e.g. ZAI_CODING_CN_API_KEY, KIMI_API_KEY,
                             MINIMAX_API_KEY, ANTHROPIC_API_KEY. Keys entered via
                             /models are saved to config and used instead.
  NO_COLOR                   Disable coloured output.
  FOCKETCODE_SESSION_DIR     Override session storage directory.
  FOCKETCODE_CONFIG_DIR      Override config/key storage directory.

SKILLS
  Skills are <name>/SKILL.md packs (frontmatter 'name' + 'description', then a
  markdown body). Discovered from ~/.focketcode/skills/ (global) and
  .focketcode/skills/ (project, up to the git root). The model 'read's a
  SKILL.md to use one; /skill <name> forces a load.

SLASH COMMANDS (interactive)
  /models   Pick a provider + model; prompts for the API key if missing.
  /status   Show active model, key status, and config path.
  /statusline [cmd]   Set/show the status line; 'off' disables, 'default' builtin.
  /help     Show commands.   /tools   List enabled tools.
  /tasks    List this project's persistent tasks (the task_* tools' store).
  /skills   List discovered skills.
  /skill <name> [args]   Load a skill's instructions and run one turn.
  /sessions   List + switch to a past session for this directory.
  /clear    Clear the transcript (starts a fresh session).    /save [name]  Save the session.
  /quit     Exit.
"#
    ));
}

/* --------------------------- slash vocabulary ---------------------------- */

/// Map a dispatched command to its `/`-menu history key, or None to skip
/// recording (quit/exit/help/unknown aren't useful as recents).
const RECORDED_COMMANDS: &[&str] = &[
    "models",
    "status",
    "statusline",
    "tools",
    "skills",
    "sessions",
    "save",
    "clear",
    "tasks",
];

fn history_key_for(cmd: &str, rest: &[String]) -> Option<String> {
    if cmd == "skill" {
        return rest.first().map(|n| format!("skill:{n}"));
    }
    if cmd == "model" {
        return Some("models".to_string()); // `/model` is an alias for `/models`
    }
    if RECORDED_COMMANDS.contains(&cmd) {
        return Some(cmd.to_string());
    }
    None
}

/// Built-in slash command names (the switch in the REPL handles these).
const BUILTIN_COMMAND_NAMES: &[&str] = &[
    "help",
    "models",
    "model",
    "status",
    "statusline",
    "tools",
    "skills",
    "skill",
    "sessions",
    "clear",
    "save",
    "tasks",
    "quit",
    "exit",
];

struct ResolvedCommand {
    cmd: String,
    rest: Vec<String>,
}

/// Vocabulary of recognised slash commands: builtins + `skill:<name>` entries.
fn command_vocab(skills: &[crate::skills::Skill]) -> std::collections::HashSet<String> {
    let mut set: std::collections::HashSet<String> = BUILTIN_COMMAND_NAMES
        .iter()
        .map(|s| s.to_string())
        .collect();
    for s in skills {
        set.insert(format!("skill:{}", s.name));
    }
    set
}

/// Find a slash command anywhere in the line — not just at the start — so it
/// can be invoked mid-sentence ("review /skill:brutal-review src/foo.ts
/// please"). Unknown `/`-tokens (paths) fall through to the model.
fn resolve_slash_command(input: &str, skills: &[crate::skills::Skill]) -> Option<ResolvedCommand> {
    let tokens: Vec<&str> = input.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    let known = command_vocab(skills);
    let mut idx: Option<usize> = None;
    for (i, t) in tokens.iter().enumerate() {
        if let Some(name) = t.strip_prefix('/') {
            if known.contains(name) {
                idx = Some(i);
                break;
            }
        }
    }
    let idx = idx?;
    let raw = tokens[idx].trim_start_matches('/');
    let before: Vec<String> = tokens[..idx].iter().map(|s| s.to_string()).collect();
    let after: Vec<String> = tokens[idx + 1..].iter().map(|s| s.to_string()).collect();
    if let Some(name) = raw.strip_prefix("skill:") {
        let mut rest = vec![name.to_string()];
        rest.extend(before);
        rest.extend(after);
        return Some(ResolvedCommand {
            cmd: "skill".into(),
            rest,
        });
    }
    if raw == "skill" {
        // "/skill <name> [args...]" — the name is the first token after the command.
        let name = after
            .first()
            .or(before.first())
            .cloned()
            .unwrap_or_default();
        let remaining: Vec<String> = if !after.is_empty() {
            after[1..].to_vec()
        } else {
            before[1..].to_vec()
        };
        let mut rest = vec![name];
        rest.extend(before);
        rest.extend(remaining);
        rest.retain(|t| !t.is_empty());
        return Some(ResolvedCommand {
            cmd: "skill".into(),
            rest,
        });
    }
    // Built-in: ignore the preamble; pass the postamble (e.g. `/save <name>`).
    Some(ResolvedCommand {
        cmd: raw.to_string(),
        rest: after,
    })
}

/* --------------------------- slash completion ---------------------------- */

/// The slash-menu + completion vocabulary: builtins (with descriptions) +
/// discovered skills as "/skill:<name>". Sorted by token for stable ranking.
fn slash_items(skills: &[crate::skills::Skill]) -> Vec<crate::slash_menu::SlashItem> {
    let mut v = crate::slash_menu::builtin_items();
    for s in skills {
        v.push(crate::slash_menu::SlashItem {
            token: format!("/skill:{}", s.name),
            desc: s.description.clone(),
        });
    }
    v.sort_by(|a, b| a.token.cmp(&b.token));
    v
}

/// Pure candidate matcher behind the rustyline helper (unit-testable without
/// a TTY). Finds the whitespace-delimited token at `pos`; if it starts with
/// `/`, returns the token's start offset plus every candidate extending it.
/// Non-slash tokens (plain text, paths already complete) yield nothing.
pub fn slash_completions(candidates: &[String], line: &str, pos: usize) -> (usize, Vec<String>) {
    let pos = pos.min(line.len());
    let start = line[..pos]
        .rfind(char::is_whitespace)
        .map(|i| i + 1)
        .unwrap_or(0);
    let token = &line[start..pos];
    if !token.starts_with('/') {
        return (pos, vec![]);
    }
    let matches = candidates
        .iter()
        .filter(|c| c.starts_with(token))
        .cloned()
        .collect();
    (start, matches)
}

/// rustyline helper: Tab-completes slash commands (builtins + `skill:<name>`)
/// anywhere in the line, mirroring mid-sentence command resolution.
struct SlashHelper {
    candidates: Vec<String>,
}

impl rustyline::completion::Completer for SlashHelper {
    type Candidate = rustyline::completion::Pair;
    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &rustyline::Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Self::Candidate>)> {
        let (start, matches) = slash_completions(&self.candidates, line, pos);
        Ok((
            start,
            matches
                .into_iter()
                .map(|m| rustyline::completion::Pair {
                    display: m.clone(),
                    replacement: m,
                })
                .collect(),
        ))
    }
}
impl rustyline::hint::Hinter for SlashHelper {
    type Hint = String;
}
impl rustyline::highlight::Highlighter for SlashHelper {}
impl rustyline::validate::Validator for SlashHelper {}
impl rustyline::Helper for SlashHelper {}

/// The text on either side of the cursor when the `/` dropdown was triggered:
/// `(prefix, suffix)`. A chosen command is spliced in between them, so `/`
/// works mid-line (`abc /command xyz`), not just on an empty buffer.
type MenuTrigger = Arc<Mutex<Option<(String, String)>>>;

/// rustyline key handler: pressing `/` at a *word boundary* (buffer start, or
/// right after whitespace) records the surrounding text and accepts the line
/// so the caller can open the live slash dropdown. Anywhere else `/` inserts
/// normally (returns None).
///
/// Keying off buffer/cursor state — not "was `/` the first keystroke" — means
/// the dropdown opens after clearing earlier text and mid-line, matching how
/// the reference UI derives its command menu purely from the input value.
/// See [`slash_menu::read_line`].
struct OpenMenuOnSlash {
    trigger: MenuTrigger,
}

impl rustyline::ConditionalEventHandler for OpenMenuOnSlash {
    fn handle(
        &self,
        _evt: &rustyline::Event,
        _n: rustyline::RepeatCount,
        _positive: bool,
        ctx: &rustyline::EventContext,
    ) -> Option<rustyline::Cmd> {
        let line = ctx.line();
        let pos = ctx.pos().min(line.len());
        // A word boundary: buffer start or immediately after whitespace.
        let at_boundary = pos == 0 || line[..pos].ends_with(char::is_whitespace);
        if at_boundary {
            *self.trigger.lock().unwrap() =
                Some((line[..pos].to_string(), line[pos..].to_string()));
            Some(rustyline::Cmd::AcceptLine)
        } else {
            None // mid-token → default: insert '/'
        }
    }
}

/* ------------------------------ line input ------------------------------- */

/// Shared line-input seam for the REPL, --ask confirm, and the /models picker
/// (one source, never a double-read).
struct LineReader {
    rl: Arc<Mutex<rustyline::Editor<SlashHelper, rustyline::history::DefaultHistory>>>,
    /// Pauses the mid-turn key watcher while a sub-prompt owns stdin.
    suspend: crate::keys::SuspendFlag,
    /// Menu entries (builtins + skills) for the live slash dropdown.
    slash_items: Vec<crate::slash_menu::SlashItem>,
    /// Set by [`OpenMenuOnSlash`] when `/` is pressed at a word boundary;
    /// read (and cleared) around each rustyline call in `next_line`.
    menu_trigger: MenuTrigger,
}

impl LineReader {
    fn new() -> rustyline::Result<LineReader> {
        // List completion: first Tab shows candidates, then cycles.
        let config = rustyline::Config::builder()
            .completion_type(rustyline::CompletionType::List)
            .build();
        let menu_trigger: MenuTrigger = Arc::new(Mutex::new(None));
        let mut editor = rustyline::Editor::<SlashHelper, rustyline::history::DefaultHistory>::with_config(config)?;
        // Bind `/` to open the dropdown at a word boundary.
        editor.bind_sequence(
            rustyline::KeyEvent::from('/'),
            rustyline::EventHandler::Conditional(Box::new(OpenMenuOnSlash {
                trigger: menu_trigger.clone(),
            })),
        );
        Ok(LineReader {
            rl: Arc::new(Mutex::new(editor)),
            suspend: new_suspend_flag(),
            slash_items: vec![],
            menu_trigger,
        })
    }

    /// Install slash-command support: the live dropdown menu on a leading `/`
    /// plus Tab completion of mid-sentence `/`-tokens.
    fn set_slash_candidates(&mut self, items: Vec<crate::slash_menu::SlashItem>) {
        let tokens: Vec<String> = items.iter().map(|i| i.token.clone()).collect();
        self.rl
            .lock()
            .unwrap()
            .set_helper(Some(SlashHelper { candidates: tokens }));
        self.slash_items = items;
    }

    /// The flag that pauses the mid-turn key watcher while a prompt owns stdin.
    fn suspend_flag(&self) -> crate::keys::SuspendFlag {
        self.suspend.clone()
    }

    async fn next_line(&self, prompt: &str) -> Option<String> {
        let rl = self.rl.clone();
        let p = prompt.to_string();
        let items = self.slash_items.clone();
        let trigger = self.menu_trigger.clone();
        self.suspend.store(true, Ordering::Relaxed);
        // rustyline / the slash dropdown draw at the current cursor position;
        // with the pinned layout active that must be the fixed input row (a
        // no-op when the layout is inactive).
        crate::layout::goto_input();
        let r = tokio::task::spawn_blocking(move || {
            let mut rl = rl.lock().unwrap();
            let recents = crate::menu_history::load_recent_commands();
            // read_fn: one rustyline read. `/` at a word boundary (see
            // `OpenMenuOnSlash`) accepts the line and leaves `(prefix, suffix)`
            // in `trigger` → open the dropdown spliced between them. Anything
            // else is a plain line.
            let line = crate::slash_menu::read_line(&p, &items, &recents, |pr, initial| {
                *trigger.lock().unwrap() = None;
                let res = if initial.is_empty() {
                    rl.readline(pr)
                } else {
                    rl.readline_with_initial(pr, (initial, ""))
                };
                let line = res.ok()?;
                match trigger.lock().unwrap().take() {
                    Some((prefix, suffix)) => Some(crate::slash_menu::LineRead::OpenMenu {
                        prefix,
                        suffix,
                    }),
                    None => Some(crate::slash_menu::LineRead::Line(line)),
                }
            })?;
            let _ = rl.add_history_entry(line.as_str());
            Some(line)
        })
        .await;
        self.suspend.store(false, Ordering::Relaxed);
        // Control (and the terminal cursor) is back from rustyline: put the
        // cursor back in the output region before anything else prints.
        crate::layout::goto_output();
        r.ok()?
    }

    /// Masked read for API keys (falls back to plain if no TTY).
    async fn read_secret(&self, prompt: &str) -> String {
        let p = prompt.to_string();
        self.suspend.store(true, Ordering::Relaxed);
        crate::layout::goto_input();
        let r = tokio::task::spawn_blocking(move || {
            rpassword::prompt_password(&p)
                .unwrap_or_default()
                .trim()
                .to_string()
        })
        .await;
        self.suspend.store(false, Ordering::Relaxed);
        crate::layout::goto_output();
        r.unwrap_or_default()
    }
}

/* ------------------------------ print mode ------------------------------ */

/// Read all of stdin (used by print mode when piped).
async fn read_stdin() -> String {
    use std::io::IsTerminal;
    if std::io::stdin().is_terminal() {
        return String::new();
    }
    tokio::task::spawn_blocking(|| {
        use std::io::Read;
        let mut data = String::new();
        let _ = std::io::stdin().lock().read_to_string(&mut data);
        data.trim().to_string()
    })
    .await
    .unwrap_or_default()
}

async fn run_print(harness: &mut Harness, prompt: &str) -> Result<(), HarnessError> {
    let renderer = terminal_renderer();
    harness
        .prompt(prompt, Arc::new(move |e| renderer.on_event(&e)))
        .await?;
    out("\n");
    Ok(())
}

/* --------------------------- interactive REPL --------------------------- */

/// Interactive session picker for `/sessions`. Lists this cwd's sessions
/// (newest first) with a preview, prompts for a number.
async fn pick_session(cwd: &str, reader: &LineReader) -> Option<String> {
    let sessions = list_sessions(cwd);
    if sessions.is_empty() {
        out(&format!("  No sessions found for {cwd}.\n"));
        return None;
    }
    out("  Sessions (newest first):\n");
    for (i, s) in sessions.iter().enumerate() {
        let date = chrono::DateTime::from_timestamp_millis(s.updated_at as i64)
            .map(|d| d.format("%Y-%m-%d %H:%M:%S").to_string())
            .unwrap_or_default();
        let kb = format!("{:.1}", s.bytes as f64 / 1024.0);
        out(&format!(
            "    \x1b[36m{}\x1b[0m. {}  \x1b[2m{} msgs · {kb}KB · {date}\x1b[0m\n       \x1b[2m{}\x1b[0m\n",
            i + 1,
            s.id,
            s.messages,
            s.preview
        ));
    }
    out("  Resume number (Enter to cancel): ");
    let ans = reader
        .next_line("")
        .await
        .unwrap_or_default()
        .trim()
        .to_string();
    let n: usize = ans.parse().unwrap_or(0);
    if n < 1 || n > sessions.len() {
        out("  Cancelled.\n");
        return None;
    }
    Some(sessions[n - 1].id.clone())
}

/// A simple line-based `/` command menu. Shows builtins + skills, recents first.
/// Non-TTY fallback: on a real terminal, typing `/` opens the live
/// filterable dropdown (`slash_menu`) instead and this never triggers.
async fn run_command_menu(reader: &LineReader, skills: &[crate::skills::Skill]) -> Option<String> {
    struct Entry {
        label: String,
        desc: String,
    }
    let recents = crate::menu_history::load_recent_commands();
    let mut entries: Vec<Entry> = vec![];
    let push = |label: String, desc: &str, entries: &mut Vec<Entry>| {
        if entries.iter().any(|e| e.label == label) {
            return;
        }
        entries.push(Entry {
            label,
            desc: desc.to_string(),
        });
    };
    let builtins = crate::slash_menu::builtin_items();
    let desc_for = |name: &str| -> &str {
        builtins
            .iter()
            .find(|i| i.token == format!("/{name}"))
            .map(|i| i.desc.as_str())
            .unwrap_or("")
    };
    // Recents first (deduped), then the full list.
    for r in &recents {
        if let Some(name) = r.strip_prefix("skill:") {
            push(format!("/skill {name}"), "recent skill", &mut entries);
        } else {
            push(format!("/{r}"), desc_for(r), &mut entries);
        }
    }
    for name in [
        "models",
        "status",
        "statusline",
        "tools",
        "tasks",
        "skills",
        "sessions",
        "save",
        "clear",
        "help",
        "quit",
    ] {
        push(format!("/{name}"), desc_for(name), &mut entries);
    }
    for s in skills {
        push(format!("/skill {}", s.name), &s.description, &mut entries);
    }

    out("  Commands:\n");
    for (i, e) in entries.iter().enumerate() {
        out(&format!(
            "    \x1b[36m{:>2}\x1b[0m. {} \x1b[2m{}\x1b[0m\n",
            i + 1,
            e.label,
            e.desc
        ));
    }
    out(&format!(
        "  {}\n",
        "\x1b[2mEnter number, command, or blank to cancel:\x1b[0m"
    ));
    let ans = reader.next_line("").await?.trim().to_string();
    if ans.is_empty() {
        return None;
    }
    if let Ok(n) = ans.parse::<usize>() {
        return entries.get(n.saturating_sub(1)).map(|e| e.label.clone());
    }
    if ans.starts_with('/') {
        Some(ans)
    } else {
        entries
            .iter()
            .find(|e| e.label.trim_start_matches('/') == ans)
            .map(|e| e.label.clone())
    }
}

async fn run_interactive(
    mut harness: Harness,
    start_name: Option<String>,
    continue_session: bool,
    ask: bool,
) -> rustyline::Result<()> {
    let mut reader = LineReader::new()?;
    // Live slash menu + Tab completion: builtins + discovered skills
    // (snapshot at startup — the skill set doesn't change mid-session).
    reader.set_slash_candidates(slash_items(&harness.skills));

    // Resolve the session id + seed transcript. Order: explicit --name >
    // --continue (most recent) > fresh id. JSONL is primary; legacy single-JSON
    // sessions are a one-time fallback so old data isn't lost.
    let session_id: String = if let Some(name) = start_name.clone() {
        name
    } else if continue_session {
        most_recent_session(&harness.cwd)
            .map(|s| s.id)
            .unwrap_or_else(new_session_id)
    } else {
        new_session_id()
    };

    let mut seed_messages = load_transcript(&harness.cwd, &session_id);
    let mut migrated = false;
    if seed_messages.is_empty() && continue_session && start_name.is_none() {
        // Migration: a pre-JSONL run saved a single-JSON `last-<hash>.json` blob.
        if let Some(legacy) = load_session(&last_session_id(&harness.cwd)) {
            if !legacy.is_empty() {
                seed_messages = legacy;
                migrated = true;
                out(&format!(
                    "  Migrated a legacy session ({} messages) into JSONL.\n",
                    seed_messages.len()
                ));
            }
        }
    }
    if !seed_messages.is_empty() {
        let n = seed_messages.len();
        harness.seed(seed_messages.clone());
        if migrated {
            append_messages(&harness.cwd, &session_id, &seed_messages);
        }
        out(&format!("  Resumed session {session_id} ({n} messages).\n"));
    } else if continue_session {
        out(&format!(
            "  No previous session found for {}.\n",
            harness.cwd
        ));
    }
    harness.mark_persisted();

    // HITL seam: confirm reuses the shared line reader.
    if ask {
        let r = Arc::new(reader);
        let confirm: ConfirmFn = {
            let r = r.clone();
            Arc::new(move |tc| {
                let r = r.clone();
                Box::pin(async move {
                    let input = serde_json::to_string(&tc.input).unwrap_or_else(|_| "{}".into());
                    let shown = if input.chars().count() > 70 {
                        format!("{}…", input.chars().take(70).collect::<String>())
                    } else {
                        input
                    };
                    let ans = r
                        .next_line(&format!(
                            "  \x1b[33mrun {}({shown})? [y/N]\x1b[0m ",
                            tc.name
                        ))
                        .await
                        .unwrap_or_default()
                        .trim()
                        .to_lowercase();
                    if ans == "q" {
                        std::process::exit(0);
                    }
                    ans == "y" || ans == "yes"
                })
            })
        };
        harness.set_confirm(Some(confirm));
        // reader moved into Arc; re-wrap for the loop below.
        return run_interactive_with_reader(harness, r, session_id).await;
    }

    let reader = Arc::new(reader);
    run_interactive_with_reader(harness, reader, session_id).await
}

async fn run_interactive_with_reader(
    mut harness: Harness,
    reader: Arc<LineReader>,
    mut session_id: String,
) -> rustyline::Result<()> {
    let active = harness.get_active_model();
    out(&format!(
        "\x1b[1mfocketcode\x1b[0m \x1b[2mv{VERSION}\x1b[0m — model: {}/{} | cwd: {}\n  Type your request. Type / for commands & skills, /models to switch provider, /quit to exit.\n  \x1b[2mesc interrupts a turn (context kept); typing mid-turn queues input into the conversation.\x1b[0m\n\n",
        active.provider, active.model, harness.cwd
    ));

    let mut running = true;
    while running {
        // Status line: user-customizable shell command (or built-in default)
        // rendered above the prompt. Computed fresh each turn.
        let sl_cmd = get_status_line();
        let active = harness.get_active_model();
        let prov_name = get_provider(&active.provider)
            .map(|p| p.display_name.to_string())
            .unwrap_or_else(|| active.provider.clone());
        let sl_text = compute_status_line(
            sl_cmd.as_deref(),
            &StatusLineCtx {
                provider_id: active.provider.clone(),
                model_id: active.model.clone(),
                provider_display_name: prov_name,
                cwd: harness.cwd.clone(),
                session_id: session_id.clone(),
                usage: harness.usage(),
                context_window: harness.context_window(),
            },
        )
        .await;
        // Pin (or refresh) the status/prompt footer for this round. Falls
        // back to a no-op linear REPL on a non-TTY or too-short terminal.
        crate::layout::enter(sl_text.as_deref(), 0);

        // Mid-turn input typed while the agent worked takes priority: process
        // queued lines (in order) before asking for fresh input.
        let mut line = match take_injection(&harness.injections()) {
            Some(queued) => {
                out(&format!("\x1b[36m❯\x1b[0m \x1b[2m{queued} (queued)\x1b[0m\n"));
                queued
            }
            None => match reader.next_line("\x1b[36m❯\x1b[0m ").await {
                Some(l) => l,
                None => break,
            },
        };
        // Typing "/" then Enter opens the (line-based) command menu.
        if line.trim() == "/" {
            match run_command_menu(&reader, &harness.skills).await {
                None => continue,
                Some(cmd) => line = cmd,
            }
        }
        let input = line.trim().to_string();
        if input.is_empty() {
            continue;
        }

        // Resolve a slash command — leading OR mid-sentence. Unknown `/`-tokens
        // (paths like /etc/hosts) yield None and fall through to the model.
        let resolved = resolve_slash_command(&input, &harness.skills);
        if input.starts_with('/') && resolved.is_none() {
            let token = input.split_whitespace().next().unwrap_or(&input);
            out(&format!("  Unknown command: {token}\n"));
            continue;
        }
        if let Some(resolved) = resolved {
            let cmd = resolved.cmd.as_str();
            let rest = &resolved.rest;
            match cmd {
                "quit" | "exit" => {
                    append_messages(&harness.cwd, &session_id, harness.new_messages());
                    harness.mark_persisted();
                    out(&format!("  Session {session_id} saved.\n"));
                    running = false;
                }
                "help" => {
                    out(
                        "  /models /status /tools /tasks /skills /skill <name> [args] /sessions /clear /save [name] /help /quit\n",
                    );
                }
                "models" | "model" => {
                    let current = harness.get_active_model();
                    let r = reader.clone();
                    let sel = pick_model(
                        move || {
                            let r = r.clone();
                            async move { r.next_line("").await }
                        },
                        {
                            let r = reader.clone();
                            move |prompt: String| {
                                let r = r.clone();
                                async move { r.read_secret(&prompt).await }
                            }
                        },
                        Some((&current.provider, &current.model)),
                    )
                    .await;
                    if let Some(sel) = sel {
                        if let Err(e) = harness.set_model(&sel.provider, &sel.model) {
                            out(&format!("  \x1b[31mCould not switch: {e}\x1b[0m\n"));
                        }
                    }
                }
                "status" => {
                    let a = harness.get_active_model();
                    out(&format!("  version: {VERSION}\n"));
                    out(&format!("  active: {}/{}\n", a.provider, a.model));
                    out(&format!("  config: {}\n", get_config_path().display()));
                    out(&format!(
                        "  statusline: {}\n",
                        get_status_line().unwrap_or_else(|| "(default)".into())
                    ));
                    if !harness.todos().is_empty() {
                        let done = harness
                            .todos()
                            .iter()
                            .filter(|t| t.status == crate::types::TodoStatus::Completed)
                            .count();
                        out(&format!("  tasks: {done}/{} done\n", harness.todos().len()));
                    }
                }
                "statusline" => {
                    let arg = rest.join(" ").trim().to_string();
                    if arg.is_empty() {
                        let cur = get_status_line();
                        out(&format!(
                            "  current: {}\n  \x1b[2mSet with: /statusline <command>  (stdin = JSON context)\x1b[0m\n  \x1b[2mDisable:  /statusline off   Built-in: /statusline default\x1b[0m\n",
                            match cur {
                                Some(c) => format!("\x1b[36m{c}\x1b[0m"),
                                None => "\x1b[2m(default)\x1b[0m".to_string(),
                            }
                        ));
                    } else {
                        set_status_line(&arg);
                        if arg == "off" {
                            out("  \x1b[2mstatusline disabled\x1b[0m\n");
                        } else {
                            out(
                                "  \x1b[32m✓\x1b[0m statusline set. It renders above the prompt next turn.\n",
                            );
                        }
                    }
                }
                "tools" => {
                    let lines: Vec<String> = harness
                        .tools
                        .iter()
                        .map(|t| format!("  {}: {}", t.name, t.description))
                        .collect();
                    out(&(lines.join("\n") + "\n"));
                }
                "tasks" => {
                    let listing = format_task_list(&harness.cwd, None);
                    let lines: Vec<String> =
                        listing.split('\n').map(|l| format!("  {l}")).collect();
                    out(&(lines.join("\n") + "\n"));
                }
                "skills" => {
                    if harness.skills.is_empty() {
                        out("  No skills found. Add one at ~/.focketcode/skills/<name>/SKILL.md\n");
                    } else {
                        let lines: Vec<String> = harness
                            .skills
                            .iter()
                            .map(|s| {
                                format!("  {} [{}] — {}", s.name, s.source.as_str(), s.description)
                            })
                            .collect();
                        out(&(lines.join("\n") + "\n"));
                    }
                }
                "skill" => {
                    // /skill <name> [args...] — force-load a skill's body into the
                    // transcript and run one turn.
                    let skill_name = rest.first().cloned().unwrap_or_default();
                    if skill_name.is_empty() {
                        out("  Usage: /skill <name> [args...]\n");
                    } else {
                        match find_skill(&harness.skills, &skill_name) {
                            SkillMatch::None => {
                                out(&format!(
                                    "  No skill matching \"{skill_name}\". Try /skills.\n"
                                ));
                            }
                            SkillMatch::Ambiguous(names) => {
                                out(&format!(
                                    "  Ambiguous: {}. Be more specific.\n",
                                    names.join(", ")
                                ));
                            }
                            SkillMatch::Found(skill) => {
                                let body = read_skill_body(&skill);
                                if body.is_empty() {
                                    out(&format!("  Skill \"{}\" has no body.\n", skill.name));
                                } else {
                                    let args = rest[1..].join(" ");
                                    let text = if args.is_empty() {
                                        body
                                    } else {
                                        format!("{body}\n\nUser args: {args}")
                                    };
                                    out(&format!(
                                        "  \x1b[35m❯ loading skill: {}\x1b[0m\n\n",
                                        skill.name
                                    ));
                                    drive_turn(&mut harness, &text, &reader, &session_id).await;
                                }
                            }
                        }
                    }
                }
                "clear" => {
                    harness.seed(vec![]);
                    session_id = new_session_id();
                    harness.mark_persisted();
                    out(&format!(
                        "  Transcript cleared. New session: {session_id}.\n"
                    ));
                }
                "sessions" => {
                    if let Some(picked) = pick_session(&harness.cwd, &reader).await {
                        let msgs = load_transcript(&harness.cwd, &picked);
                        let n = msgs.len();
                        harness.seed(msgs);
                        session_id = picked;
                        harness.mark_persisted();
                        out(&format!(
                            "  Switched to session {session_id} ({n} messages).\n"
                        ));
                    }
                }
                "save" => {
                    // Export the current transcript to a named JSONL session.
                    let name = rest.first().cloned().unwrap_or_else(|| session_id.clone());
                    append_messages(&harness.cwd, &name, harness.new_messages());
                    harness.mark_persisted();
                    out(&format!(
                        "  Saved to {}\n",
                        session_file_path(&harness.cwd, &name).display()
                    ));
                }
                _ => {
                    out(&format!("  Unknown command: /{cmd}\n"));
                }
            }
            // Feed the `/` menu's recent-commands list (skips no-ops + unknowns).
            record_recent_command(history_key_for(cmd, rest).as_deref());
            continue;
        }

        // Drive one agent turn.
        out("\n");
        drive_turn(&mut harness, &input, &reader, &session_id).await;
    }
    crate::layout::exit();
    Ok(())
}

/// Drive one agent turn with the mid-turn key watcher armed: ESC/Ctrl+C
/// interrupts the model (context kept), and lines typed mid-turn are queued
/// into the conversation (injected at the next model call, or processed as
/// follow-up input after the turn). Then persist the transcript delta.
///
/// Layout: the status line + input row stay pinned at the terminal bottom for
/// the whole session (see `layout`); turn output scrolls in the region above
/// them — the caller has already entered/refreshed it for this round.
async fn drive_turn(harness: &mut Harness, input: &str, reader: &Arc<LineReader>, session_id: &str) {
    let renderer = terminal_renderer();
    let outcome = {
        // Watcher lives exactly for the turn; dropped (terminal restored) here.
        let _watcher = KeyWatcher::start(
            harness.interrupt_handle(),
            harness.injections(),
            reader.suspend_flag(),
        );
        harness
            .prompt(input, Arc::new(move |ev: FlowEvent| renderer.on_event(&ev)))
            .await
    };
    match outcome {
        Ok(o) => {
            if o.interrupted {
                out("\x1b[2m  (turn interrupted — context kept)\x1b[0m\n");
            }
            if o.recovered_from_overflow {
                out("\x1b[2m  (context overflow — oldest turns elided, turn retried)\x1b[0m\n");
            }
        }
        Err(e) => out(&format!("\x1b[31m  Error: {e}\x1b[0m\n")),
    }
    out("\n");
    append_messages(&harness.cwd, session_id, harness.new_messages());
    harness.mark_persisted();
}

/* --------------------------------- main --------------------------------- */

/// Build the harness, applying the last-selected model from config if present.
fn build_harness(mut opts: HarnessOptions) -> Result<Harness, HarnessError> {
    let cfg = load_config();
    // CLI flags win; otherwise reuse the saved default model for the provider.
    if opts.model.is_none()
        && cfg.default_model.is_some()
        && cfg.default_provider.as_deref() == Some(opts.provider.as_str())
    {
        opts.model = cfg.default_model;
    }
    Harness::new(opts)
}

async fn async_main() -> Result<i32, HarnessError> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let parsed = parse_args(&argv);

    let mut harness = match build_harness(parsed.opts.clone()) {
        Ok(h) => h,
        Err(e) => {
            // MissingKey in print mode is fatal; in interactive we fall back to fake.
            let msg = e.to_string();
            if parsed.print {
                err_out(&format!(
                    "\x1b[31m{msg}\nUse /models (interactive) to set a key,\nor set the env var / run with --provider fake.\x1b[0m\n"
                ));
                return Ok(1);
            }
            err_out(&format!(
                "\x1b[33m{msg}\nStarting in offline (fake) mode — use /models to connect a provider.\x1b[0m\n\n"
            ));
            let mut opts = parsed.opts.clone();
            opts.provider = "fake".to_string();
            Harness::new(opts)?
        }
    };

    // Ctrl+C during a turn cancels it cooperatively (LLM stream, running
    // tools); at any other time — or on a second press — exit with code 130.
    install_ctrlc_watcher(harness.interrupt_handle());

    if parsed.print {
        let piped = read_stdin().await;
        let prompt_text = [parsed.positional.join("\n\n"), piped]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        if prompt_text.is_empty() {
            err_out("No prompt given (pass a message or pipe stdin).\n");
            return Ok(1);
        }
        run_print(&mut harness, &prompt_text).await?;
        return Ok(0);
    }

    run_interactive(harness, parsed.name, parsed.continue_session, parsed.ask)
        .await
        .map_err(|e| HarnessError::Serde(e.to_string()))?;
    Ok(0)
}

/// CLI entry point. Returns the process exit code.
pub async fn run() -> i32 {
    match async_main().await {
        Ok(code) => code,
        Err(e) => {
            err_out(&format!("Fatal: {e}\n"));
            1
        }
    }
}

/// Watch for SIGINT: while a turn is running, cancel it cooperatively via the
/// harness's interrupt slot (the LLM stream, tools, and the flow all observe
/// the token); otherwise — or on a second press — exit with the customary 130.
/// During line editing, rustyline captures ^C as a keypress before SIGINT is
/// raised, so this watcher only fires while the agent is actually working.
fn install_ctrlc_watcher(
    slot: std::sync::Arc<std::sync::Mutex<Option<focket_rs::CancellationToken>>>,
) {
    tokio::spawn(async move {
        loop {
            if tokio::signal::ctrl_c().await.is_err() {
                return;
            }
            let token = slot.lock().unwrap().take();
            match token {
                Some(token) => {
                    err_out("\x1b[2m^C — cancelling turn (Ctrl+C again to exit)\x1b[0m\n");
                    token.cancel();
                }
                None => std::process::exit(130),
            }
        }
    });
}
