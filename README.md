# focketcode-rs

A minimal agentic coding harness for the terminal — the Rust port of
[focketcode](https://github.com/medeirosjoaquim/focketcode) — built on the
[`focket-rs`](https://crates.io/crates/focket-rs) node-graph engine.

The "model ↔ tools" loop of a coding agent (à la pi.dev) expressed as a
two-node cyclic graph: **Decide** (one LLM turn) ⇄ **RunTools** (partitioned,
concurrency-aware tool execution), with sub-agents as isolated sub-flows and
parallel sub-agent swarms on a focket-rs `ForkJoin`.

<p align="center">
  <img src="demo/focketcode.gif" width="820" alt="focketcode screencast: the offline fake provider listing files and reading notes.md through the real tool loop">
</p>

The screencast runs fully offline (`--provider fake`) — it exercises the real
Decide ⇄ RunTools loop and the built-in tools (`ls`, `read`) without any API
key. See [`demo/`](demo/) to regenerate it.

## Install

```bash
./install.sh                 # asks which folder to install into (default: ~/.local/bin)
# or: cargo install --path . # installs into ~/.cargo/bin
```

## Usage

```bash
focket                                 # interactive REPL (default)
focket -p "list the files"             # print mode: one turn, then exit
cat README.md | focket -p "summarize"
focket --provider fake                 # offline demo (no API key)
focket --ask                           # confirm each tool call (HITL)
focket --continue                      # resume last session for this directory
```

Providers (pick via `/models` in the REPL; keys are stored in
`~/.focketcode/config.json`, mode 0600):

| id | protocol | env var |
|---|---|---|
| `zai-coding` | openai | `ZAI_CODING_CN_API_KEY` |
| `kimi-coding` | anthropic | `KIMI_API_KEY` |
| `minimax` | anthropic | `MINIMAX_API_KEY` |
| `anthropic` | anthropic | `ANTHROPIC_API_KEY` |
| `fake` | — | none (offline, drives the real tool loop) |

Interactive slash commands: `/models /status /statusline /tools /tasks
/skills /skill <name> [args] /sessions /clear /save [name] /help /quit`.
Type `/` + Enter for a numbered menu.

Built-in tools: `read write edit bash ls grep todo task parallel_tasks
task_create task_update task_list task_get` — including hash-guarded edits
(`read` reports a `#XXXX` content hash; `edit` refuses stale anchors).

## Develop

```bash
cargo build
cargo test          # 44 offline tests (scripted clients + canned SSE)
```

See [AGENTS.md](AGENTS.md) for the module map, porting conventions, and the
(intentional) scope cuts vs the TypeScript original.

## License

ISC
