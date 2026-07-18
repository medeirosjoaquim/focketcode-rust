# focketcode-rs

A minimal agentic coding harness built on the
[`focket-rs`](https://crates.io/crates/focket-rs) node-graph engine.

## What it is

A pi.dev-style "model ↔ tools" agent loop expressed as a **two-node cyclic
graph** on focket-rs:

```
Decide ── "tools" ──▶ RunTools ── default edge ──▶ Decide
   └── no tool calls → terminate
```

- **Decide**: one LLM turn (streams tokens; hands pending tool calls over).
- **RunTools**: partitions calls by concurrency-safety (consecutive read-only
  calls run in parallel; mutating calls serially), folds results back.
- Sub-agents (`task` tool) = isolated sub-flows over fresh transcripts
  (recursion depth ≤ 1 by construction — no delegation tools inside).
- Swarms (`parallel_tasks` tool) = focket-rs **`ForkJoin`** with bounded
  concurrency, `fail_fast: false`, per-branch event buffering + serialized
  flush.
- **ESC interrupts the model** (context kept): the turn aborts cooperatively,
  committed assistant turns/tool results stay in the transcript, and partial
  streamed text is appended as a truncated assistant message.
- **Mid-turn input injection**: lines typed while the agent works are queued
  (`keys.rs` → `FlowDeps.injections`) and injected as user messages before the
  next model call (Decide.prep); leftovers are processed as follow-up input
  after the turn.

## Build / test / run

```bash
cargo build                      # dev build
cargo test                       # 79 tests, all offline (scripted/canned SSE)
cargo run -- --provider fake     # interactive REPL, offline demo (no API key)
cargo run -- -p "list the files" # print mode (one turn, then exit)
cargo install --path .           # installs the `focket` binary (package stays `focketcode-rs`)
./install.sh                     # interactive: prompts for install dir (default ~/.local/bin),
                                 # or `./install.sh <dir>` / `INSTALL_DIR=<dir>` non-interactive
```

## Layout

| Module | Contents |
|---|---|
| `src/types.rs` | Anthropic-shape messages, `ToolDef`, `AgentShared`, `LlmClient` trait |
| `src/flow.rs` | **focket-rs graph**: Decide/RunTools nodes, `build_agent_flow`, `run_sub_agent`, `run_parallel_sub_agents` (ForkJoin), `FlowEvent` |
| `src/request_prep.rs` | **token savings**: request-time wire shaping — thinking stripped, stale + duplicate tool results elided (transcript untouched) |
| `src/web.rs` | `web_fetch` backend: fetch → readability main-content extraction → markdown (script/style stripped, 3MB download cap, 50KB output cap) |
| `src/llm.rs` | `AnthropicClient` (SSE), `OpenAiCompatibleClient` (SSE), `FakeClient`, `create_client` factory |
| `src/tools.rs` | 14 built-in tools + FNV-1a (UTF-16) file hash + output caps |
| `src/tasks.rs` | persistent task store (`blocks`/`blocked_by`, symmetric edges) |
| `src/harness.rs` | `Harness`: system prompt, sessions glue, hot-swap `set_model`, per-turn interrupt token, `prompt() → PromptOutcome` (context kept on abort, partial-text tap) |
| `src/keys.rs` | mid-turn key watcher (termios): ESC/Ctrl+C cancels the turn, typed lines queue into `injections`; pause flag for sub-prompts |
| `src/layout.rs` | **pinned bottom layout**: status + input row fixed at the terminal bottom, turn output confined to a scroll region above (DECSTBM); watcher echo routed to the input row |
| `src/cli.rs` | args, print mode, REPL, slash commands, exit codes |
| `src/render.rs` | markdown→ANSI, spinner, 💭 thinking, todo panel |
| `src/providers.rs` | 5-provider registry (fake/anthropic/zai-coding/kimi-coding/minimax) |
| `src/config.rs` | `~/.focketcode/config.json` (0600), key resolution |
| `src/sessions.rs` | JSONL transcripts under `~/.focketcode/projects/<enc-cwd>/` |
| `src/skills.rs` | SKILL.md discovery (user + project up to git root) |
| `src/statusline.rs` | status line: JSON-stdin shell command + builtin default |
| `src/model_listing.rs` | live `/models` fetch + merge + 60s cache |
| `src/picker.rs` | `/models` provider+model picker, API-key prompt |
| `src/menu_history.rs` | MRU slash commands |
| `src/version.rs` | `VERSION` = crate version |

- The `/` command menu is a simple numbered line-based menu (type `/` +
  Enter); slash commands work identically typed out, including mid-sentence
  `/skill:name` resolution. The REPL uses `rustyline` (editing + history).

Tests (`tests/`): `agent.rs` (8), `hashguard.rs` (6), `tasks_store.rs` (8),
`subagents.rs` (6), `providers_config.rs` (3), `render.rs` (7),
`statusline.rs` (4), `wire.rs` (5, canned-SSE wire tests), `interrupt.rs` (5,
ESC interrupt + injection), `layout.rs` (6, pinned-layout escape sequences),
plus `request_prep.rs` (11, elision + thinking
strip) and `web_fetch.rs` (10, conversion + local-server fetch). Helpers in
`tests/common/mod.rs`.

## Conventions & gotchas

- **focket-rs `Shared` is `serde_json::Value`**: `AgentShared` is
  serialized/deserialized at node boundaries (prep/post). Deps (client, tools,
  emit) live on the node structs behind `Arc`, never in `shared`.
- **Hot-swap**: `FlowDeps.llm` is `Arc<RwLock<Arc<dyn LlmClient>>>`; Decide
  reads it at call time so `/models` works without rebuilding the flow.
- **FNV-1a hashes run over UTF-16 code units** for `compute_file_hash`
  (`{:04X}` of low 16 bits), task-list ids and session ids (`{:x}` of full 32
  bits). Do not "fix" to bytes — existing sessions/task files depend on it.
- **Exact output strings matter**: tool results, error messages, and renderer
  formats are pinned by tests byte-for-byte.
- **Env overrides** (read lazily): `FOCKETCODE_CONFIG_DIR`,
  `FOCKETCODE_SESSION_DIR`, `FOCKETCODE_TASKS_DIR`, `NO_COLOR`,
  `FOCKETCODE_FORCE_COLOR`, plus per-provider `*_API_KEY` vars.
- **Token-saving knobs** (all request-time; the stored transcript is never
  rewritten): thinking blocks are streamed to the renderer and persisted but
  stripped from outgoing requests; tool results past the recency window (last
  8, ≥2000 chars) and byte-identical duplicate results are elided with
  markers. `FOCKETCODE_ELIDE_OFF` disables, `FOCKETCODE_ELIDE_KEEP_RECENT` /
  `FOCKETCODE_ELIDE_MIN_CHARS` tune the window. `FOCKETCODE_SUBAGENT_MODEL`
  (`provider:model`, or bare `model` for the current provider) routes
  `task`/`parallel_tasks` sub-agents to a cheaper model. The Anthropic client
  adds ephemeral `cache_control` breakpoints (system + last tool + last
  block) **only for provider `anthropic`** — Anthropic-compatible endpoints
  (kimi-coding, minimax) rely on server-side caching.
- Env-mutating tests set the *same* value from every test or serialize behind
  a lock (`std::env::set_var` is `unsafe` in edition 2024).
- The kimi-coding provider must send `User-Agent: KimiCLI/1.5` (registered in
  `providers.rs`) — the endpoint rejects other user agents.
- **ESC / Ctrl+C**: `cli.rs` installs a SIGINT watcher over the harness's
  interrupt slot, and arms a termios key watcher (`keys.rs`) around every
  turn — ESC or a byte-level ^C cancels the token: the flow aborts, `read_sse`
  stops streaming (clients also have 15s connect / 120s per-read timeouts so
  stalled providers fail instead of hanging), and `bash` kills the child.
  `Harness.prompt` then re-syncs `shared` (completed rounds survive), appends
  any tapped partial text as a truncated assistant message, and returns
  `PromptOutcome { interrupted: true }` — the REPL prints "(turn interrupted —
  context kept)". A second Ctrl+C (or one at idle) exits with code 130.
  During line editing rustyline consumes ^C as a keypress before SIGINT fires;
  the watcher's `suspend` flag keeps it from fighting rustyline / --ask /
  read_secret sub-prompts for stdin.
- **Pinned layout**: `drive_turn` wraps each turn in `layout::enter/exit`:
  the scroll region is confined to rows 1..H-2 (DECSTBM) while the status
  line (H-1) and prompt/input row (H) stay pinned — streaming output never
  pushes them off-screen. The `KeyWatcher`'s typed-char echo goes to the
  input row via save/restore cursor sequences; every write (renderer, bash
  stream, watcher) passes one global mutex in `layout`. Disabled on non-TTY
  or < 8 rows. Turn end retires the pinned rows and the REPL continues
  linearly at the true bottom.
- **Mid-turn injection**: `keys.rs` queues typed lines into
  `FlowDeps.injections`; `Decide.prep` drains the queue into the transcript
  (user messages) before each model call. Sub-agents/swarm branches get
  `injections: None` — queued input only ever reaches the main flow. Lines
  left over when the turn ends are popped first at the next REPL prompt.
