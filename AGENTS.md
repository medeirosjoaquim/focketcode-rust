# focketcode-rs

A minimal agentic coding harness — the **Rust port of
[focketcode](../focketcode)** (TypeScript/Bun, v1.0.6) — built on the
[`focket-rs`](https://crates.io/crates/focket-rs) node-graph engine (the Rust
port of `focketplow`). Version is kept in parity with the TS package.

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

## Build / test / run

```bash
cargo build                      # dev build
cargo test                       # 56 tests, all offline (scripted/canned SSE)
cargo run -- --provider fake     # interactive REPL, offline demo (no API key)
cargo run -- -p "list the files" # print mode (one turn, then exit)
cargo install --path .           # installs the `focket` binary (package stays `focketcode-rs`)
./install.sh                     # interactive: prompts for install dir (default ~/.local/bin),
                                 # or `./install.sh <dir>` / `INSTALL_DIR=<dir>` non-interactive
```

## Layout (mirrors the TS `src/` one-to-one)

| Module | Ports | Contents |
|---|---|---|
| `src/types.rs` | `types.ts` | Anthropic-shape messages, `ToolDef`, `AgentShared`, `LlmClient` trait |
| `src/flow.rs` | `flow.ts` | **focket-rs graph**: Decide/RunTools nodes, `build_agent_flow`, `run_sub_agent`, `run_parallel_sub_agents` (ForkJoin), `FlowEvent` |
| `src/request_prep.rs` | — | **token savings**: request-time wire shaping — thinking stripped, stale + duplicate tool results elided (transcript untouched) |
| `src/llm.rs` | `llm.ts` | `AnthropicClient` (SSE), `OpenAiCompatibleClient` (SSE), `FakeClient`, `create_client` factory |
| `src/tools.rs` | `tools.ts` | 13 built-in tools + FNV-1a (UTF-16) file hash + output caps |
| `src/tasks.rs` | `tasks.ts` | persistent task store (`blocks`/`blocked_by`, symmetric edges) |
| `src/harness.rs` | `harness.ts` | `Harness`: system prompt, sessions glue, hot-swap `set_model` |
| `src/cli.rs` | `cli.ts` | args, print mode, REPL, slash commands, exit codes |
| `src/render.rs` | `render.ts` | markdown→ANSI, spinner, 💭 thinking, todo panel |
| `src/providers.rs` | `providers.ts` | 5-provider registry (fake/anthropic/zai-coding/kimi-coding/minimax) |
| `src/config.rs` | `config.ts` | `~/.focketcode/config.json` (0600), key resolution |
| `src/sessions.rs` | `sessions.ts` | JSONL transcripts under `~/.focketcode/projects/<enc-cwd>/` |
| `src/skills.rs` | `skills.ts` | SKILL.md discovery (user + project up to git root) |
| `src/statusline.rs` | `statusline.ts` | status line: JSON-stdin shell command + builtin default |
| `src/model_listing.rs` | `model-listing.ts` | live `/models` fetch + merge + 60s cache |
| `src/picker.rs` | `picker.ts` | `/models` provider+model picker, API-key prompt |
| `src/menu_history.rs` | `menu-history.ts` | MRU slash commands |
| `src/version.rs` | `version.ts` | `VERSION` = crate version |

Tests (`tests/`) port the TS suite: `agent.rs` (7), `hashguard.rs` (6),
`tasks_store.rs` (8), `subagents.rs` (6), `providers_config.rs` (3),
`render.rs` (7), `statusline.rs` (4), `wire.rs` (4, canned-SSE wire tests
replacing the TS fetch mocks), plus `request_prep.rs` (11, elision + thinking
strip). Helpers in `tests/common/mod.rs`.

## Conventions & gotchas

- **focket-rs `Shared` is `serde_json::Value`**: `AgentShared` is
  serialized/deserialized at node boundaries (prep/post). Deps (client, tools,
  emit) live on the node structs behind `Arc`, never in `shared`.
- **Hot-swap**: `FlowDeps.llm` is `Arc<RwLock<Arc<dyn LlmClient>>>`; Decide
  reads it at call time so `/models` works without rebuilding the flow.
- **FNV-1a hashes run over UTF-16 code units** (JS `charCodeAt` semantics) for
  `compute_file_hash` (`{:04X}` of low 16 bits), task-list ids and session ids
  (`{:x}` of full 32 bits). Do not "fix" to bytes — output compatibility.
- **Exact output strings matter**: tool results, error messages, and renderer
  formats are pinned by tests to match the TS version byte-for-byte.
- **Env overrides** (read lazily, like the TS): `FOCKETCODE_CONFIG_DIR`,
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
  (kimi-coding, minimax) rely on server-side caching and keep the exact TS
  wire shape.
- Env-mutating tests set the *same* value from every test or serialize behind
  a lock (`std::env::set_var` is `unsafe` in edition 2024).
- Provider catalog data (base URLs, headers, models) is copied verbatim from
  the TS registry, including `User-Agent: KimiCLI/1.5` for kimi-coding.

## Intentional scope cuts vs the TS original

- **The raw-mode `/` dropdown menu** (`src/menu.ts`, ~400 lines of keypress
  handling) is replaced by a simple numbered line-based menu (type `/` +
  Enter). Slash commands work identically typed out, including mid-sentence
  `/skill:name` resolution. The REPL uses `rustyline` (editing + history)
  instead of node readline.
- `openai-client`/`model-listing` network tests use a local canned-SSE server
  instead of a mocked global `fetch`.
- Everything else (tools, tasks, sessions, skills, status line, picker,
  renderer, providers, fake client, exit codes) is a faithful port.
