//! File-backed persistent task store — a single-process port of Claude Code's
//! V2 task system. Tasks live on disk per project (keyed by a cwd hash),
//! survive sessions, and form a dependency graph via `blocks` / `blocked_by`
//! (kept symmetric by the mutators).
//!
//! `next_id` is the high-water mark — ids are never reused, even after deletes.
//!
//! Contrast with the `todo` tool: todos are the EPHEMERAL in-session plan panel;
//! tasks are PERSISTENT work items with dependencies.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// Tasks dir override honoured lazily (tests).
fn tasks_dir() -> PathBuf {
    if let Ok(d) = std::env::var("FOCKETCODE_TASKS_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".focketcode")
        .join("tasks")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Pending,
    InProgress,
    Completed,
}

impl TaskStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            TaskStatus::Pending => "pending",
            TaskStatus::InProgress => "in_progress",
            TaskStatus::Completed => "completed",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "pending" => TaskStatus::Pending,
            "in_progress" => TaskStatus::InProgress,
            "completed" => TaskStatus::Completed,
            _ => return None,
        })
    }
}

/// A persistent work item. Field names mirror Claude Code's Task schema.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Task {
    pub id: u64,
    /// Short imperative title ("Add login endpoint").
    pub subject: String,
    /// What done looks like, context, pointers.
    pub description: String,
    /// Present-progressive form shown while in_progress.
    #[serde(rename = "activeForm", skip_serializing_if = "Option::is_none")]
    pub active_form: Option<String>,
    pub status: TaskStatus,
    /// Ids this task blocks (they can't start until this completes).
    #[serde(default)]
    pub blocks: Vec<u64>,
    /// Ids blocking this task (this can't go in_progress until they complete).
    #[serde(rename = "blockedBy", default)]
    pub blocked_by: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<HashMap<String, String>>,
    #[serde(rename = "createdAt")]
    pub created_at: u64,
    #[serde(rename = "updatedAt")]
    pub updated_at: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskList {
    /// High-water mark: the id the NEXT created task gets. Never reused.
    next_id: u64,
    tasks: Vec<Task>,
}

/// FNV-1a 32-bit over UTF-16 code units (JS `charCodeAt` semantics) — the same
/// scheme as the per-directory session id and the file hash in tools.rs.
pub fn fnv1a32_utf16(s: &str) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for u in s.encode_utf16() {
        h ^= u as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

/// Stable per-project list id: FNV-1a 32-bit of the cwd, full hex (unpadded).
pub fn task_list_id(cwd: &str) -> String {
    format!("{:x}", fnv1a32_utf16(cwd))
}

pub fn task_list_path(cwd: &str) -> PathBuf {
    tasks_dir().join(format!("{}.json", task_list_id(cwd)))
}

fn load_list(cwd: &str) -> TaskList {
    let file = task_list_path(cwd);
    let Ok(raw) = std::fs::read_to_string(&file) else {
        return TaskList {
            next_id: 1,
            tasks: vec![],
        };
    };
    let parsed: Option<TaskList> = serde_json::from_str(&raw).ok();
    match parsed {
        Some(l) if l.next_id >= 1 => l,
        Some(mut l) => {
            l.next_id = l.tasks.len() as u64 + 1;
            l
        }
        None => TaskList {
            next_id: 1,
            tasks: vec![],
        },
    }
}

fn save_list(cwd: &str, list: &TaskList) {
    let _ = std::fs::create_dir_all(tasks_dir());
    let json = serde_json::to_string_pretty(list).unwrap_or_else(|_| "{}".into());
    let _ = std::fs::write(task_list_path(cwd), json);
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/* -------------------------------- queries ------------------------------- */

pub fn list_tasks(cwd: &str, status: Option<TaskStatus>) -> Vec<Task> {
    let mut tasks = load_list(cwd).tasks;
    tasks.sort_by_key(|t| t.id);
    match status {
        Some(s) => tasks.into_iter().filter(|t| t.status == s).collect(),
        None => tasks,
    }
}

pub fn get_task(cwd: &str, id: u64) -> Option<Task> {
    load_list(cwd).tasks.into_iter().find(|t| t.id == id)
}

/* ------------------------------- mutations ------------------------------ */

pub struct CreateTaskInput {
    pub subject: String,
    pub description: String,
    pub active_form: Option<String>,
    pub metadata: Option<HashMap<String, String>>,
}

pub fn create_task(cwd: &str, input: CreateTaskInput) -> Task {
    let mut list = load_list(cwd);
    let now = now_ms();
    let task = Task {
        id: list.next_id,
        subject: input.subject,
        description: input.description,
        active_form: input.active_form,
        status: TaskStatus::Pending,
        blocks: vec![],
        blocked_by: vec![],
        metadata: input.metadata,
        created_at: now,
        updated_at: now,
    };
    list.next_id += 1;
    list.tasks.push(task.clone());
    save_list(cwd, &list);
    task
}

#[derive(Default)]
pub struct TaskPatch {
    pub status: Option<TaskStatus>,
    pub deleted: bool,
    pub subject: Option<String>,
    pub description: Option<String>,
    pub active_form: Option<String>,
    pub add_blocks: Option<Vec<u64>>,
    pub add_blocked_by: Option<Vec<u64>>,
    pub metadata: Option<HashMap<String, String>>,
}

pub fn update_task(cwd: &str, id: u64, patch: TaskPatch) -> Result<Task, String> {
    let mut list = load_list(cwd);
    let now = now_ms();

    let Some(idx) = list.tasks.iter().position(|t| t.id == id) else {
        return Err(format!("task #{id} not found"));
    };
    let subjects: HashMap<u64, String> = list
        .tasks
        .iter()
        .map(|t| (t.id, t.subject.clone()))
        .collect();
    let statuses: HashMap<u64, TaskStatus> = list.tasks.iter().map(|t| (t.id, t.status)).collect();
    let subject_of = |tid: u64| {
        subjects
            .get(&tid)
            .cloned()
            .unwrap_or_else(|| format!("#{tid}"))
    };

    // Blocked-claim rejection (ported): a task can't go in_progress while any
    // blocker is incomplete.
    if patch.status == Some(TaskStatus::InProgress) {
        let blockers: Vec<u64> = list.tasks[idx]
            .blocked_by
            .iter()
            .copied()
            .filter(|tid| {
                statuses
                    .get(tid)
                    .is_some_and(|s| *s != TaskStatus::Completed)
            })
            .collect();
        if !blockers.is_empty() {
            let why = blockers
                .iter()
                .map(|tid| {
                    format!(
                        "#{} \"{}\" ({})",
                        tid,
                        subject_of(*tid),
                        statuses[tid].as_str()
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "task #{id} is blocked by {why}. Complete the blocker(s) first."
            ));
        }
    }

    // Dependency edges are kept symmetric on both tasks.
    for other in patch.add_blocks.clone().unwrap_or_default() {
        let Some(oidx) = list.tasks.iter().position(|t| t.id == other) else {
            return Err(format!("task #{other} not found (addBlocks)"));
        };
        if !list.tasks[idx].blocks.contains(&other) {
            list.tasks[idx].blocks.push(other);
        }
        if !list.tasks[oidx].blocked_by.contains(&id) {
            list.tasks[oidx].blocked_by.push(id);
        }
        list.tasks[oidx].updated_at = now;
    }
    for other in patch.add_blocked_by.clone().unwrap_or_default() {
        let Some(oidx) = list.tasks.iter().position(|t| t.id == other) else {
            return Err(format!("task #{other} not found (addBlockedBy)"));
        };
        if !list.tasks[idx].blocked_by.contains(&other) {
            list.tasks[idx].blocked_by.push(other);
        }
        if !list.tasks[oidx].blocks.contains(&id) {
            list.tasks[oidx].blocks.push(id);
        }
        list.tasks[oidx].updated_at = now;
    }

    if patch.deleted {
        // Remove and strip all references so no dangling ids remain.
        let task = list.tasks[idx].clone();
        list.tasks.retain(|t| t.id != id);
        for t in &mut list.tasks {
            t.blocks.retain(|x| *x != id);
            t.blocked_by.retain(|x| *x != id);
        }
        save_list(cwd, &list);
        let mut done = task;
        done.status = TaskStatus::Completed;
        return Ok(done);
    }

    let task = &mut list.tasks[idx];
    if let Some(s) = patch.status {
        task.status = s;
    }
    if let Some(v) = patch.subject {
        task.subject = v;
    }
    if let Some(v) = patch.description {
        task.description = v;
    }
    if let Some(v) = patch.active_form {
        task.active_form = Some(v);
    }
    if let Some(md) = patch.metadata {
        let entry = task.metadata.get_or_insert_with(HashMap::new);
        for (k, v) in md {
            entry.insert(k, v);
        }
    }
    task.updated_at = now;
    let task = task.clone();
    save_list(cwd, &list);
    Ok(task)
}

/* ------------------------------ formatting ------------------------------ */

fn mark(t: &Task) -> &'static str {
    match t.status {
        TaskStatus::Completed => "☑",
        TaskStatus::InProgress => "◐",
        TaskStatus::Pending => "☐",
    }
}

/// One-line-per-task rendering with dependencies resolved to subjects — the
/// shape Claude Code's TaskList returns to the model.
pub fn format_task_list(cwd: &str, status: Option<TaskStatus>) -> String {
    let all = list_tasks(cwd, None);
    let shown: Vec<&Task> = match status {
        Some(s) => all.iter().filter(|t| t.status == s).collect(),
        None => all.iter().collect(),
    };
    if shown.is_empty() {
        return match status {
            Some(s) => format!("No {} tasks.", s.as_str()),
            None => "No tasks. Create one with task_create.".to_string(),
        };
    }
    let by_id: HashMap<u64, &Task> = all.iter().map(|t| (t.id, t)).collect();
    let lines: Vec<String> = shown
        .iter()
        .map(|t| {
            let mut deps: Vec<String> = vec![];
            let blocked_by: Vec<u64> = t
                .blocked_by
                .iter()
                .copied()
                .filter(|tid| by_id.contains_key(tid))
                .collect();
            let blocks: Vec<u64> = t
                .blocks
                .iter()
                .copied()
                .filter(|tid| by_id.contains_key(tid))
                .collect();
            if !blocked_by.is_empty() {
                let list = blocked_by
                    .iter()
                    .map(|tid| format!("#{} \"{}\"", tid, by_id[tid].subject))
                    .collect::<Vec<_>>()
                    .join(", ");
                deps.push(format!("blocked by {list}"));
            }
            if !blocks.is_empty() {
                let list = blocks
                    .iter()
                    .map(|tid| format!("#{tid}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                deps.push(format!("blocks {list}"));
            }
            let dep_str = if deps.is_empty() {
                String::new()
            } else {
                format!(" — {}", deps.join("; "))
            };
            format!(
                "{} #{} [{}] {}{}",
                mark(t),
                t.id,
                t.status.as_str(),
                t.subject,
                dep_str
            )
        })
        .collect();
    let pending = all
        .iter()
        .filter(|t| t.status == TaskStatus::Pending)
        .count();
    let in_progress = all
        .iter()
        .filter(|t| t.status == TaskStatus::InProgress)
        .count();
    let completed = all
        .iter()
        .filter(|t| t.status == TaskStatus::Completed)
        .count();
    format!(
        "{} task(s) ({} done, {} in progress, {} pending)\n{}",
        all.len(),
        completed,
        in_progress,
        pending,
        lines.join("\n")
    )
}

fn iso(ms: u64) -> String {
    chrono::DateTime::from_timestamp_millis(ms as i64)
        .map(|d| d.to_rfc3339_opts(chrono::SecondsFormat::Millis, true))
        .unwrap_or_default()
}

pub fn format_task(cwd: &str, t: &Task) -> String {
    let by_id: HashMap<u64, Task> = list_tasks(cwd, None)
        .into_iter()
        .map(|x| (x.id, x))
        .collect();
    let ref_of = |tid: u64| match by_id.get(&tid) {
        Some(x) => format!("#{} \"{}\"", tid, x.subject),
        None => format!("#{tid}"),
    };
    let mut lines = vec![
        format!("#{} [{}] {}", t.id, t.status.as_str(), t.subject),
        format!("description: {}", t.description),
    ];
    if let Some(af) = &t.active_form {
        lines.push(format!("activeForm: {af}"));
    }
    if !t.blocked_by.is_empty() {
        lines.push(format!(
            "blockedBy: {}",
            t.blocked_by
                .iter()
                .map(|id| ref_of(*id))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !t.blocks.is_empty() {
        lines.push(format!(
            "blocks: {}",
            t.blocks
                .iter()
                .map(|id| ref_of(*id))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if let Some(md) = &t.metadata {
        if !md.is_empty() {
            lines.push(format!(
                "metadata: {}",
                serde_json::to_string(md).unwrap_or_default()
            ));
        }
    }
    lines.push(format!("created: {}", iso(t.created_at)));
    lines.push(format!("updated: {}", iso(t.updated_at)));
    lines.join("\n")
}
