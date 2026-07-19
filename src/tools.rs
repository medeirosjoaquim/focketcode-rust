//! focketcode's built-in tool set — the pi defaults (`read`, `write`, `edit`,
//! `bash`, `ls`, `grep`). Each tool is a pure [`ToolDef`]: a JSON schema the
//! model sees plus an async `run`. They operate relative to the harness `cwd`.

use crate::tasks::{self, CreateTaskInput, TaskPatch, TaskStatus};
use crate::types::{BoxFuture, SubAgentType, Todo, TodoStatus, ToolContext, ToolDef};
use serde_json::{Value, json};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

pub const MAX_READ_BYTES: usize = 50_000;
pub const MAX_BASH_OUTPUT: usize = 20_000;

/// Resolve a path against cwd, allowing absolute paths too (lexical, like
/// Node's `path.resolve` — no symlink resolution).
pub fn resolve_path(cwd: &str, p: &str) -> PathBuf {
    let path = Path::new(p);
    if path.is_absolute() {
        normalize(path)
    } else {
        normalize(&Path::new(cwd).join(path))
    }
}

/// Lexical normalization: resolve "." and ".." components without touching the
/// filesystem (Node `path.resolve` semantics).
fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                let is_root = out == Path::new("/");
                if is_root {
                    // "/.." → "/"
                } else if out.as_os_str().is_empty() || out.ends_with("..") {
                    out.push("..");
                } else {
                    out.pop();
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Node's `path.relative(from, to)` for absolute paths.
pub fn relative(from: &Path, to: &Path) -> String {
    let from = normalize(from);
    let to = normalize(to);
    let fc: Vec<_> = from.components().collect();
    let tc: Vec<_> = to.components().collect();
    let mut i = 0;
    while i < fc.len() && i < tc.len() && fc[i] == tc[i] {
        i += 1;
    }
    let mut out = PathBuf::new();
    for _ in i..fc.len() {
        out.push("..");
    }
    for c in &tc[i..] {
        out.push(c.as_os_str());
    }
    out.to_string_lossy().into_owned()
}

/// Truncate giant outputs so they don't blow the context window. Slices by
/// chars (JS UTF-16-ish semantics); the footer reports UTF-8 bytes.
pub fn cap(s: &str, max: usize) -> String {
    let bytes = s.len();
    if bytes <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}\n…(truncated, {bytes} bytes total)")
}

/// 4-hex content hash (FNV-1a 32-bit over UTF-16 code units, low 16 bits,
/// uppercase) — the minimal port of oh-my-pi hashline's snapshot tag. `read`
/// reports it in its header; `edit` accepts it as `hash` and refuses to apply
/// when the live file no longer matches (stale-read guard).
pub fn compute_file_hash(text: &str) -> String {
    format!("{:04X}", crate::tasks::fnv1a32_utf16(text) & 0xffff)
}

fn str_arg(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(|v| match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    })
}

fn num_arg(args: &Value, key: &str) -> Option<f64> {
    args.get(key).and_then(|v| match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    })
}

fn tool(
    name: &str,
    description: &str,
    input_schema: Value,
    concurrency_safe: bool,
    run: impl Fn(Value, ToolContext) -> BoxFuture<'static, Result<String, String>>
    + Send
    + Sync
    + 'static,
) -> ToolDef {
    ToolDef {
        name: name.to_string(),
        description: description.to_string(),
        input_schema,
        concurrency_safe,
        run: Arc::new(run),
    }
}

/* -------------------------------- read ---------------------------------- */

fn read_tool() -> ToolDef {
    tool(
        "read",
        "Read the contents of a text file. Use offset/limit for large files. \
         Returns up to ~50KB; larger files are truncated. The header line reports \
         the line count and a content hash (#XXXX) — pass it to `edit` as `hash` \
         to guard against editing a file that changed since you read it.",
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path (relative to cwd or absolute)."},
                "offset": {"type": "number", "description": "1-indexed line to start reading from."},
                "limit": {"type": "number", "description": "Maximum number of lines to read."}
            },
            "required": ["path"]
        }),
        true,
        |args, ctx| {
            Box::pin(async move {
                let path = resolve_path(&ctx.cwd, &str_arg(&args, "path").unwrap_or_default());
                let offset = num_arg(&args, "offset").unwrap_or(1.0);
                let limit = num_arg(&args, "limit");
                let data = match tokio::fs::read_to_string(&path).await {
                    Ok(d) => d,
                    Err(e) => return Ok(format!("Error reading {}: {e}", path.display())),
                };
                let lines: Vec<&str> = data.split('\n').collect();
                let start = (offset as i64 - 1).max(0) as usize;
                let end = match limit {
                    Some(l) if l.is_finite() => {
                        start.saturating_add(l.max(0.0) as usize).min(lines.len())
                    }
                    _ => lines.len(),
                };
                let slice = if start < lines.len() {
                    &lines[start..end.max(start)]
                } else {
                    &[][..]
                };
                // Header carries the FULL file's hash (not the slice's) so an
                // edit anchored on it verifies the whole file's state.
                let rel = {
                    let r = relative(Path::new(&ctx.cwd), &path);
                    if r.is_empty() {
                        path.display().to_string()
                    } else {
                        r
                    }
                };
                Ok(format!(
                    "{} ({} lines, #{})\n{}",
                    rel,
                    lines.len(),
                    compute_file_hash(&data),
                    cap(&slice.join("\n"), MAX_READ_BYTES)
                ))
            })
        },
    )
}

/* -------------------------------- write --------------------------------- */

fn write_tool() -> ToolDef {
    tool(
        "write",
        "Write content to a file, creating it (and parent dirs) if missing, \
         overwriting if it exists. Use for new files or full rewrites.",
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["path", "content"]
        }),
        false,
        |args, ctx| {
            Box::pin(async move {
                let path = resolve_path(&ctx.cwd, &str_arg(&args, "path").unwrap_or_default());
                let content = str_arg(&args, "content").unwrap_or_default();
                if let Some(parent) = path.parent() {
                    if let Err(e) = tokio::fs::create_dir_all(parent).await {
                        return Ok(format!("Error writing {}: {e}", path.display()));
                    }
                }
                match tokio::fs::write(&path, &content).await {
                    Ok(()) => {
                        let rel = relative(Path::new(&ctx.cwd), &path);
                        let rel = if rel.is_empty() {
                            path.display().to_string()
                        } else {
                            rel
                        };
                        // JS string length semantics (UTF-16 code units).
                        Ok(format!(
                            "Wrote {} bytes to {rel}.",
                            content.encode_utf16().count()
                        ))
                    }
                    Err(e) => Ok(format!("Error writing {}: {e}", path.display())),
                }
            })
        },
    )
}

/* --------------------------------- edit --------------------------------- */

/// Count occurrences with JS `indexOf` semantics (overlapping, from prev+1).
fn count_occurrences(haystack: &str, needle: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let mut count = 0;
    let mut start = 0;
    while start <= haystack.len() {
        let Some(pos) = haystack[start..].find(needle) else {
            break;
        };
        count += 1;
        start += pos + 1;
        while start < haystack.len() && !haystack.is_char_boundary(start) {
            start += 1;
        }
    }
    count
}

fn edit_tool() -> ToolDef {
    tool(
        "edit",
        "Make precise edits to a file using exact text replacement. oldText must \
         match uniquely. Supports multiple disjoint replacements in one call. \
         Pass `hash` (from `read`) to refuse the edit when the file changed since \
         you read it; the result includes the new hash for chaining follow-up edits.",
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"oldText": {"type": "string"}, "newText": {"type": "string"}},
                        "required": ["oldText", "newText"]
                    }
                },
                "hash": {
                    "type": "string",
                    "description": "Optional 4-hex content hash from `read` (e.g. \"#A3F9\"). When given, the edit is refused if the file changed since that read — re-read and retry."
                }
            },
            "required": ["path", "edits"]
        }),
        false,
        |args, ctx| {
            Box::pin(async move {
                let path = resolve_path(&ctx.cwd, &str_arg(&args, "path").unwrap_or_default());
                let rel = {
                    let r = relative(Path::new(&ctx.cwd), &path);
                    if r.is_empty() {
                        path.display().to_string()
                    } else {
                        r
                    }
                };
                let edits: Vec<(String, String)> = args
                    .get("edits")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .map(|e| {
                                (
                                    str_arg(e, "oldText").unwrap_or_default(),
                                    str_arg(e, "newText").unwrap_or_default(),
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let data = match tokio::fs::read_to_string(&path).await {
                    Ok(d) => d,
                    Err(e) => return Ok(format!("Error reading {}: {e}", path.display())),
                };
                // Stale-read guard (ported from oh-my-pi hashline).
                if let Some(hash) = args.get("hash").and_then(Value::as_str) {
                    let want = hash.trim_start_matches('#').to_uppercase();
                    let cur = compute_file_hash(&data);
                    if cur != want {
                        return Ok(format!(
                            "Error: {rel} changed since hash #{want} was captured \
                             (current hash #{cur}). Re-read the file and retry the edit."
                        ));
                    }
                }
                let mut working = data;
                for (old, new) in &edits {
                    let n = count_occurrences(&working, old);
                    if n == 0 {
                        let head: String = old.chars().take(80).collect();
                        return Ok(format!(
                            "Error: oldText not found in {}:\n{head}…",
                            path.display()
                        ));
                    }
                    if n > 1 {
                        let head: String = old.chars().take(80).collect();
                        return Ok(format!(
                            "Error: oldText is not unique in {}:\n{head}…",
                            path.display()
                        ));
                    }
                    working = working.replacen(old, new, 1);
                }
                if let Err(e) = tokio::fs::write(&path, &working).await {
                    return Ok(format!("Error writing {}: {e}", path.display()));
                }
                Ok(format!(
                    "Applied {} edit(s) to {rel}. New hash #{}.",
                    edits.len(),
                    compute_file_hash(&working)
                ))
            })
        },
    )
}

/* --------------------------------- ls ----------------------------------- */

fn ls_tool() -> ToolDef {
    tool(
        "ls",
        "List entries in a directory (relative to cwd). One path per line; \
         directories suffixed with '/'.",
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Defaults to '.' (cwd)."}
            }
        }),
        true,
        |args, ctx| {
            Box::pin(async move {
                let dir = resolve_path(
                    &ctx.cwd,
                    &str_arg(&args, "path").unwrap_or_else(|| ".".into()),
                );
                let mut rd = match tokio::fs::read_dir(&dir).await {
                    Ok(r) => r,
                    Err(e) => return Ok(format!("Error listing {}: {e}", dir.display())),
                };
                let mut names: Vec<String> = vec![];
                while let Ok(Some(entry)) = rd.next_entry().await {
                    names.push(entry.file_name().to_string_lossy().into_owned());
                }
                names.sort();
                let mut out: Vec<String> = vec![];
                for name in &names {
                    let full = dir.join(name);
                    let is_dir = tokio::fs::metadata(&full)
                        .await
                        .map(|m| m.is_dir())
                        .unwrap_or(false);
                    out.push(if is_dir {
                        format!("{name}/")
                    } else {
                        name.clone()
                    });
                }
                let rel = relative(Path::new(&ctx.cwd), &dir);
                let rel = if rel.is_empty() { ".".to_string() } else { rel };
                Ok(format!(
                    "{rel} ({} entries)\n{}",
                    names.len(),
                    out.join("\n")
                ))
            })
        },
    )
}

/* -------------------------------- grep ---------------------------------- */

/// Run a command (argv, no shell), returning combined stdout+stderr.
async fn run_shell(cmd: &[String], ctx: &ToolContext) -> Result<String, String> {
    let child = tokio::process::Command::new(&cmd[0])
        .args(&cmd[1..])
        .current_dir(&ctx.cwd)
        .envs(std::env::vars())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let pid = child.id().unwrap_or(0) as i32;
    let signal = ctx.signal.clone();
    let wait = child.wait_with_output();
    tokio::pin!(wait);
    let out = if let Some(sig) = signal {
        tokio::select! {
            res = &mut wait => res.map_err(|e| e.to_string())?,
            _ = sig.cancelled() => {
                #[cfg(unix)]
                unsafe {
                    libc::kill(pid, libc::SIGTERM);
                }
                return Err("aborted".to_string());
            }
        }
    } else {
        wait.await.map_err(|e| e.to_string())?
    };
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    Ok(s)
}

/// Recursive grep fallback when ripgrep isn't installed.
async fn node_grep(pattern: &str, root: &Path, glob: Option<&str>) -> Result<String, String> {
    let re = regex::Regex::new(pattern)
        .map_err(|e| format!("Invalid regular expression: /{pattern}/: {e}"))?;
    let glob_re = match glob {
        Some(g) => Some(
            regex::Regex::new(&g.replace('*', ".*").replace('?', "."))
                .map_err(|e| format!("Invalid glob: {e}"))?,
        ),
        None => None,
    };
    const SKIP: &[&str] = &["node_modules", ".git", "dist", ".next", "build", "coverage"];
    let mut results: Vec<String> = vec![];
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    let mut visited = 0usize;
    while let Some(dir) = stack.pop() {
        if visited >= 4000 {
            break;
        }
        let mut rd = match tokio::fs::read_dir(&dir).await {
            Ok(r) => r,
            Err(_) => continue,
        };
        while let Ok(Some(entry)) = rd.next_entry().await {
            visited += 1;
            let full = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(meta) = tokio::fs::metadata(&full).await else {
                continue;
            };
            let rel = relative(root, &full);
            if meta.is_dir() {
                if !SKIP.contains(&name.as_str()) {
                    stack.push(full);
                }
            } else if meta.is_file() {
                if let Some(gre) = &glob_re {
                    if !gre.is_match(&name) {
                        continue;
                    }
                }
                let Ok(text) = tokio::fs::read_to_string(&full).await else {
                    continue; // binary/unreadable — skip
                };
                for (i, line) in text.split('\n').enumerate() {
                    if re.is_match(line) {
                        results.push(format!("{rel}:{}:{line}", i + 1));
                    }
                }
            }
        }
    }
    if results.is_empty() {
        Ok(format!("No matches for /{pattern}/."))
    } else {
        Ok(results.join("\n"))
    }
}

fn grep_tool() -> ToolDef {
    tool(
        "grep",
        "Search file contents for a pattern (regex). Uses ripgrep if available, \
         else falls back to a recursive Node scan. Returns matching lines.",
        json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern."},
                "path": {"type": "string", "description": "File or dir to search. Defaults to cwd."},
                "glob": {"type": "string", "description": "Optional file glob, e.g. '*.ts'."}
            },
            "required": ["pattern"]
        }),
        true,
        |args, ctx| {
            Box::pin(async move {
                let pattern = str_arg(&args, "pattern").unwrap_or_default();
                let target = resolve_path(
                    &ctx.cwd,
                    &str_arg(&args, "path").unwrap_or_else(|| ".".into()),
                );
                let glob = str_arg(&args, "glob");

                // Prefer ripgrep for speed + sane defaults.
                let mut cmd: Vec<String> = vec!["rg", "-n", "--no-heading", "--color=never"]
                    .into_iter()
                    .map(String::from)
                    .collect();
                if let Some(g) = &glob {
                    cmd.push("-g".into());
                    cmd.push(g.clone());
                }
                cmd.push(pattern.clone());
                cmd.push(target.to_string_lossy().into_owned());
                if let Ok(result) = run_shell(&cmd, &ctx).await {
                    if !result.contains("command not found")
                        && !result.to_lowercase().contains("no such file")
                    {
                        let capped = cap(&result, MAX_BASH_OUTPUT);
                        return Ok(if capped.is_empty() {
                            format!("No matches for /{pattern}/.")
                        } else {
                            capped
                        });
                    }
                }

                // Fallback: recursive scan.
                match node_grep(&pattern, &target, glob.as_deref()).await {
                    Ok(out) => Ok(cap(&out, MAX_BASH_OUTPUT)),
                    Err(e) => Err(e),
                }
            })
        },
    )
}

/* -------------------------------- bash ---------------------------------- */

fn bash_tool() -> ToolDef {
    tool(
        "bash",
        "Execute a bash command in cwd and return stdout+stderr (truncated to ~20KB). \
         Use for file operations (ls/rg/grep), builds, git, tests, etc.",
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to run."},
                "timeout": {"type": "number", "description": "Max seconds (default 120)."}
            },
            "required": ["command"]
        }),
        false,
        |args, ctx| {
            Box::pin(async move {
                let command = str_arg(&args, "command").unwrap_or_default();
                let timeout_sec = num_arg(&args, "timeout").unwrap_or(120.0);
                let mut child = match tokio::process::Command::new("/bin/sh")
                    .arg("-c")
                    .arg(&command)
                    .current_dir(&ctx.cwd)
                    .envs(std::env::vars())
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                {
                    Ok(c) => c,
                    Err(e) => return Ok(format!("Error running command: {e}")),
                };
                let pid = child.id().unwrap_or(0) as i32;
                let buf = Arc::new(std::sync::Mutex::new(String::new()));

                // Read stdout+stderr into one combined buffer; SIGKILL past 40KB.
                fn spawn_reader<S>(
                    mut s: S,
                    buf: Arc<std::sync::Mutex<String>>,
                    pid: i32,
                ) -> tokio::task::JoinHandle<()>
                where
                    S: tokio::io::AsyncRead + Unpin + Send + 'static,
                {
                    tokio::spawn(async move {
                        use tokio::io::AsyncReadExt;
                        let mut chunk = [0u8; 8192];
                        loop {
                            match s.read(&mut chunk).await {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    let over = {
                                        let mut b = buf.lock().unwrap();
                                        b.push_str(&String::from_utf8_lossy(&chunk[..n]));
                                        b.chars().count() > MAX_BASH_OUTPUT * 2
                                    };
                                    if over {
                                        #[cfg(unix)]
                                        unsafe {
                                            libc::kill(pid, libc::SIGKILL);
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    })
                }
                let mut readers: Vec<tokio::task::JoinHandle<()>> = vec![];
                if let Some(stdout) = child.stdout.take() {
                    readers.push(spawn_reader(stdout, buf.clone(), pid));
                }
                if let Some(stderr) = child.stderr.take() {
                    readers.push(spawn_reader(stderr, buf.clone(), pid));
                }

                // Wall-clock timeout + cooperative cancellation → SIGTERM.
                let term = |pid: i32| {
                    #[cfg(unix)]
                    unsafe {
                        libc::kill(pid, libc::SIGTERM);
                    }
                    #[cfg(not(unix))]
                    let _ = pid;
                };
                let status = {
                    let wait = child.wait();
                    tokio::pin!(wait);
                    let timeout = tokio::time::sleep(std::time::Duration::from_secs_f64(
                        timeout_sec.max(0.0),
                    ));
                    tokio::pin!(timeout);
                    if let Some(sig) = ctx.signal.clone() {
                        let cancelled = sig.cancelled();
                        tokio::pin!(cancelled);
                        tokio::select! {
                            r = &mut wait => r,
                            _ = &mut timeout => { term(pid); wait.await }
                            _ = &mut cancelled => { term(pid); wait.await }
                        }
                    } else {
                        tokio::select! {
                            r = &mut wait => r,
                            _ = &mut timeout => { term(pid); wait.await }
                        }
                    }
                };
                for r in readers {
                    let _ = r.await;
                }
                let buf = buf.lock().unwrap().clone();
                match status {
                    Ok(st) => {
                        // Signal-killed → no exit code → no suffix (Node `code` null).
                        let suffix = match st.code() {
                            Some(code) if code != 0 => format!("\n[exit code {code}]"),
                            _ => String::new(),
                        };
                        let out = format!("{}{suffix}", cap(&buf, MAX_BASH_OUTPUT));
                        Ok(if out.is_empty() {
                            "[no output]".to_string()
                        } else {
                            out
                        })
                    }
                    Err(e) => Ok(format!("Error running command: {e}")),
                }
            })
        },
    )
}

/* -------------------------------- todo ---------------------------------- */

fn todo_tool() -> ToolDef {
    tool(
        "todo",
        "Update the live task list for multi-step work. Use this when a request \
         has 3+ distinct steps: break it into ordered sub-tasks up front, then keep \
         statuses current as you progress. Send the FULL intended list each call \
         (replace semantics, not a patch). Keep exactly one task in_progress at a time \
         (the one you're actively doing); mark completed only when fully done. Skip \
         this tool for simple single-step requests.",
        json!({
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "description": "The complete, current task list (replaces the previous one).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "The task description."},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                                "description": "pending = not started, in_progress = actively working, completed = done."
                            },
                            "activeForm": {
                                "type": "string",
                                "description": "Present-progressive form shown while in_progress (e.g. 'Adding login endpoint')."
                            }
                        },
                        "required": ["content", "status"]
                    }
                }
            },
            "required": ["todos"]
        }),
        false,
        |args, ctx| {
            Box::pin(async move {
                let raw = args
                    .get("todos")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let todos: Vec<Todo> = raw
                    .iter()
                    .map(|t| Todo {
                        content: str_arg(t, "content").unwrap_or_default().trim().to_string(),
                        status: match str_arg(t, "status").as_deref() {
                            Some("in_progress") => TodoStatus::InProgress,
                            Some("completed") => TodoStatus::Completed,
                            _ => TodoStatus::Pending,
                        },
                        active_form: str_arg(t, "activeForm").map(|s| s.trim().to_string()),
                    })
                    .filter(|t| !t.content.is_empty())
                    .collect();
                // Verification nudge (ported from Claude Code's TodoWriteTool):
                // closing 3+ items in one call with no verification step anywhere
                // in the list earns a reminder. Needs the PREVIOUS list.
                let prev = ctx.get_todos.as_ref().map(|g| g()).unwrap_or_default();
                let was_done: std::collections::HashSet<&str> = prev
                    .iter()
                    .filter(|t| t.status == TodoStatus::Completed)
                    .map(|t| t.content.as_str())
                    .collect();
                let newly_done = todos
                    .iter()
                    .filter(|t| {
                        t.status == TodoStatus::Completed && !was_done.contains(t.content.as_str())
                    })
                    .count();
                let mentions_verify = todos.iter().any(|t| {
                    regex::Regex::new(r"(?i)verif|test|check|build|lint|typecheck")
                        .unwrap()
                        .is_match(&t.content)
                });
                // Apply the side effect via the flow-provided seam.
                if let Some(update) = &ctx.update_todos {
                    update(todos.clone());
                }
                let completed = todos
                    .iter()
                    .filter(|t| t.status == TodoStatus::Completed)
                    .count();
                let in_progress = todos
                    .iter()
                    .filter(|t| t.status == TodoStatus::InProgress)
                    .count();
                let pending = todos
                    .iter()
                    .filter(|t| t.status == TodoStatus::Pending)
                    .count();
                let mut result = format!(
                    "Task list updated: {} task(s) ({completed} done, {in_progress} in progress, {pending} pending).",
                    todos.len()
                );
                if newly_done >= 3 && !mentions_verify {
                    result.push_str(
                        "\n\nNote: you just completed 3+ tasks but the list has no verification \
                         step. Before wrapping up, verify the work (run the tests/build/lint) — \
                         or delegate verification to a sub-agent via `task`.",
                    );
                }
                Ok(result)
            })
        },
    )
}

/* -------------------------------- task ---------------------------------- */

fn task_tool() -> ToolDef {
    tool(
        "task",
        "Delegate a focused, self-contained sub-task to an isolated sub-agent with its \
         own context window, then receive its summary. Use this to keep the main \
         context clean when work requires lots of exploration (reading many files, \
         deep searches) — the sub-agent burns ITS context on that and returns only \
         the findings. Give a precise, scoped prompt. Presets (subagent_type): \
         'general' (default) has the same read/edit/bash/grep/ls tools; 'explore' is \
         a READ-ONLY research agent (read/ls/grep only) — prefer it for \
         'investigate X and report' / 'find all places that Y' tasks. Sub-agents \
         cannot spawn further sub-agents.",
        json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The complete, self-contained task for the sub-agent. Include all context it needs (paths, what to find/do, what to report back)."
                },
                "subagent_type": {
                    "type": "string",
                    "enum": ["general", "explore"],
                    "description": "Preset: 'general' (default, full tools) or 'explore' (read-only research: read/ls/grep only)."
                }
            },
            "required": ["prompt"]
        }),
        false,
        |args, ctx| {
            Box::pin(async move {
                let Some(spawn) = &ctx.spawn_sub_agent else {
                    return Ok("Error: sub-agents are not available in this context.".to_string());
                };
                let prompt = str_arg(&args, "prompt")
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if prompt.is_empty() {
                    return Ok("Error: `prompt` is required.".to_string());
                }
                let ty = if str_arg(&args, "subagent_type").as_deref() == Some("explore") {
                    SubAgentType::Explore
                } else {
                    SubAgentType::General
                };
                // Pass our cancellation token: ESC aborts the sub-agent too.
                Ok(spawn(prompt, ty, ctx.signal.clone()).await)
            })
        },
    )
}

/* ---------------------------- parallel_tasks ---------------------------- */

fn parallel_tasks_tool() -> ToolDef {
    tool(
        "parallel_tasks",
        "Run several independent sub-agents CONCURRENTLY, each over its own isolated \
         context, and get back one summary per task (in order). Use this when you have \
         3+ INDEPENDENT research/review/exploration tasks that don't depend on each \
         other (e.g. 'review files A, B, C separately' or 'investigate these 4 modules'). \
         Tasks run in parallel (bounded) so it's much faster than calling `task` N times. \
         Do NOT use for tasks that must share findings, or for edits to the same files.",
        json!({
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "description": "Independent sub-tasks to run in parallel. Each gets its own sub-agent.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "prompt": {
                                "type": "string",
                                "description": "Complete, self-contained task for that sub-agent (include all needed context: paths, what to find, what to report)."
                            }
                        },
                        "required": ["prompt"]
                    }
                },
                "concurrency": {
                    "type": "number",
                    "description": "Max sub-agents running at once (default 4). Lower this if hitting API rate limits."
                }
            },
            "required": ["tasks"]
        }),
        false,
        |args, ctx| {
            Box::pin(async move {
                let Some(spawn) = &ctx.spawn_parallel_sub_agents else {
                    return Ok(
                        "Error: parallel sub-agents are not available in this context.".to_string(),
                    );
                };
                let raw = args
                    .get("tasks")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let prompts: Vec<String> = raw
                    .iter()
                    .map(|t| str_arg(t, "prompt").unwrap_or_default().trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                if prompts.is_empty() {
                    return Ok("Error: `tasks` must be a non-empty array of {prompt}.".to_string());
                }
                let concurrency = num_arg(&args, "concurrency")
                    .filter(|n| *n > 0.0)
                    .map(|n| n as usize);
                // Pass our cancellation token: ESC aborts the whole swarm too.
                let summaries = spawn(prompts.clone(), concurrency, ctx.signal.clone()).await;
                // Number the summaries so the parent can reference each one.
                Ok(prompts
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let head = if p.chars().count() > 70 {
                            format!("{}…", p.chars().take(70).collect::<String>())
                        } else {
                            p.clone()
                        };
                        let summary = summaries
                            .get(i)
                            .cloned()
                            .unwrap_or_else(|| "(no summary)".to_string());
                        format!("### Sub-agent {} — {head}\n{summary}", i + 1)
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n"))
            })
        },
    )
}

/* ------------------------- persistent tasks ----------------------------- */
/* File-backed task store (tasks.rs) — a port of Claude Code's V2 task tools.
 * Unlike `todo` (ephemeral in-session plan), these PERSIST on disk per project
 * across sessions and form a dependency graph (blocks/blockedBy). */

const STATUS_ENUM: &[&str] = &["pending", "in_progress", "completed"];

fn metadata_arg(args: &Value) -> Option<std::collections::HashMap<String, String>> {
    args.get("metadata").and_then(Value::as_object).map(|obj| {
        obj.iter()
            .map(|(k, v)| {
                let s = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                (k.clone(), s)
            })
            .collect()
    })
}

fn task_create_tool() -> ToolDef {
    tool(
        "task_create",
        "Create a PERSISTENT task (stored on disk per project, survives sessions) \
         for tracking longer-lived work with dependencies. Use for work that spans \
         multiple sessions or has ordering constraints (blocks/blockedBy added via \
         task_update). For the ephemeral in-session plan panel, use `todo` instead.",
        json!({
            "type": "object",
            "properties": {
                "subject": {"type": "string", "description": "Short imperative title ('Add login endpoint')."},
                "description": {"type": "string", "description": "What done looks like, context, pointers."},
                "activeForm": {"type": "string", "description": "Present-progressive form shown while in_progress."},
                "metadata": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Optional string key/value annotations."
                }
            },
            "required": ["subject", "description"]
        }),
        false,
        |args, ctx| {
            Box::pin(async move {
                let subject = str_arg(&args, "subject")
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                let description = str_arg(&args, "description")
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if subject.is_empty() {
                    return Ok("Error: `subject` is required.".to_string());
                }
                if description.is_empty() {
                    return Ok("Error: `description` is required.".to_string());
                }
                let task = tasks::create_task(
                    &ctx.cwd,
                    CreateTaskInput {
                        subject,
                        description,
                        active_form: str_arg(&args, "activeForm").map(|s| s.trim().to_string()),
                        metadata: metadata_arg(&args),
                    },
                );
                Ok(format!("Created task #{}: {}", task.id, task.subject))
            })
        },
    )
}

fn task_update_tool() -> ToolDef {
    tool(
        "task_update",
        "Update a persistent task: change status/subject/description, merge metadata, \
         or add dependency edges (addBlocks/addBlockedBy, kept symmetric). A task \
         cannot move to in_progress while any blocker is incomplete. \
         status 'deleted' removes the task and strips references to it.",
        json!({
            "type": "object",
            "properties": {
                "id": {"type": "number", "description": "Task id (from task_create / task_list)."},
                "status": {
                    "type": "string",
                    "enum": ["pending", "in_progress", "completed", "deleted"],
                    "description": "New status. in_progress is rejected while blocked. 'deleted' removes the task."
                },
                "subject": {"type": "string"},
                "description": {"type": "string"},
                "activeForm": {"type": "string"},
                "addBlocks": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Task ids this task blocks (they can't start until this completes)."
                },
                "addBlockedBy": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Task ids blocking this task (it can't start until they complete)."
                },
                "metadata": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Merged into existing metadata."
                }
            },
            "required": ["id"]
        }),
        false,
        |args, ctx| {
            Box::pin(async move {
                let id = num_arg(&args, "id").unwrap_or(f64::NAN);
                if id.fract() != 0.0 || id < 1.0 || id.is_nan() {
                    return Ok("Error: `id` must be a positive integer.".to_string());
                }
                let id = id as u64;
                let status = str_arg(&args, "status");
                if let Some(s) = &status {
                    if s != "deleted" && !STATUS_ENUM.contains(&s.as_str()) {
                        return Ok(format!(
                            "Error: invalid status \"{s}\". Use pending|in_progress|completed|deleted."
                        ));
                    }
                }
                let ids = |key: &str| -> Option<Vec<u64>> {
                    args.get(key).and_then(Value::as_array).map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_f64)
                            .filter(|n| n.fract() == 0.0 && *n > 0.0)
                            .map(|n| n as u64)
                            .collect()
                    })
                };
                let res = tasks::update_task(
                    &ctx.cwd,
                    id,
                    TaskPatch {
                        status: status.as_deref().and_then(TaskStatus::parse),
                        deleted: status.as_deref() == Some("deleted"),
                        subject: str_arg(&args, "subject").map(|s| s.trim().to_string()),
                        description: str_arg(&args, "description").map(|s| s.trim().to_string()),
                        active_form: str_arg(&args, "activeForm").map(|s| s.trim().to_string()),
                        add_blocks: ids("addBlocks"),
                        add_blocked_by: ids("addBlockedBy"),
                        metadata: metadata_arg(&args),
                    },
                );
                match res {
                    Err(e) => Ok(format!("Error: {e}")),
                    Ok(_) if status.as_deref() == Some("deleted") => {
                        Ok(format!("Deleted task #{id}."))
                    }
                    Ok(task) => Ok(format!(
                        "Updated task #{} [{}] {}",
                        task.id,
                        task.status.as_str(),
                        task.subject
                    )),
                }
            })
        },
    )
}

fn task_list_tool() -> ToolDef {
    tool(
        "task_list",
        "List persistent tasks for this project (newest store on disk), with \
         blocks/blockedBy dependencies resolved to subjects. Optionally filter by status.",
        json!({
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["pending", "in_progress", "completed"],
                    "description": "Optional status filter."
                }
            }
        }),
        true,
        |args, ctx| {
            Box::pin(async move {
                let status = str_arg(&args, "status");
                if let Some(s) = &status {
                    if !STATUS_ENUM.contains(&s.as_str()) {
                        return Ok(format!(
                            "Error: invalid status \"{s}\". Use pending|in_progress|completed."
                        ));
                    }
                }
                Ok(tasks::format_task_list(
                    &ctx.cwd,
                    status.as_deref().and_then(TaskStatus::parse),
                ))
            })
        },
    )
}

fn task_get_tool() -> ToolDef {
    tool(
        "task_get",
        "Get the full detail of one persistent task by id (description, dependencies, metadata, timestamps).",
        json!({
            "type": "object",
            "properties": {
                "id": {"type": "number", "description": "Task id."}
            },
            "required": ["id"]
        }),
        true,
        |args, ctx| {
            Box::pin(async move {
                let id = num_arg(&args, "id").unwrap_or(f64::NAN);
                if id.fract() != 0.0 || id < 1.0 || id.is_nan() {
                    return Ok("Error: `id` must be a positive integer.".to_string());
                }
                let id = id as u64;
                match tasks::get_task(&ctx.cwd, id) {
                    None => Ok(format!("Error: task #{id} not found.")),
                    Some(task) => Ok(tasks::format_task(&ctx.cwd, &task)),
                }
            })
        },
    )
}

/* ------------------------------ web_fetch ------------------------------- */

fn web_fetch_tool() -> ToolDef {
    tool(
        "web_fetch",
        "Fetch a web page and return its main content as markdown. Boilerplate \
         (nav, ads, scripts, footers) is stripped to save context; the result \
         is truncated to ~50KB. Use for reading docs, articles, and issues. \
         Non-HTML text payloads (plain text/JSON/XML) are returned raw.",
        json!({
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The http(s) URL to fetch."}
            },
            "required": ["url"]
        }),
        true,
        |args, _ctx| {
            Box::pin(async move {
                let url = str_arg(&args, "url").unwrap_or_default();
                if url.is_empty() {
                    return Err("missing required argument: url".to_string());
                }
                crate::web::fetch_and_convert(&url).await
            })
        },
    )
}

/* ------------------------------ default set ------------------------------ */

/// The default tool set, in pi's order.
pub fn default_tools() -> Vec<ToolDef> {
    vec![
        read_tool(),
        write_tool(),
        edit_tool(),
        bash_tool(),
        ls_tool(),
        grep_tool(),
        todo_tool(),
        task_tool(),
        parallel_tasks_tool(),
        task_create_tool(),
        task_update_tool(),
        task_list_tool(),
        task_get_tool(),
        web_fetch_tool(),
    ]
}
