# demo/

`focketcode.gif` — a short README screencast of `focketcode` running fully
offline via `--provider fake`, which drives the real Decide ⇄ RunTools loop
and the built-in tools (`ls`, `read`) **without any API key**.

![focketcode screencast](focketcode.gif)

## Regenerate

```bash
cargo install --path .     # puts the `focket` binary on PATH (once)
vhs demo/demo.tape         # from the repo root
```

Prerequisites:

- [**vhs**](https://github.com/charmbracelet/vhs) ≥ 0.11 (recorded with 0.11.0).
- A monospace font. The committed GIF uses **Hack**; the theme is
  **Catppuccin Mocha**. Edit `demo.tape` (`Set FontFamily` / `Set Theme`) to
  taste — `vhs themes` lists the options.

## What the tape does

1. Spawns `bash`, sets a clean `❯` prompt, and points `FOCKETCODE_CONFIG_DIR` /
   `FOCKETCODE_SESSION_DIR` at `/tmp` so the run is hermetic (no leftover
   sessions in `~/.focketcode`).
2. `cd`s into the tiny fixture project [`project/`](project/) (`readme.md`,
   `app.py`, `notes.md`, `.gitignore`) — what the `ls` tool lists in turn 1.
3. Launches `focket --provider fake` and runs two turns:
   - **turn 1** — `list the files in this project` → `ls` tool → summary.
   - **turn 2** — `read notes.md` → `read` tool (with the `#21C4` content
     hash) → summary.
4. `/quit` saves the session and exits.

> Note: the `fake` provider lowercases the whole prompt before pattern
> matching, so filenames referenced in the demo are lowercase on purpose
> (`notes.md`, not `NOTES.md`).
