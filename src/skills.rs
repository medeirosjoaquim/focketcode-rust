//! Agent Skills — on-demand capability packages.
//!
//! Implements the core of the Agent Skills standard (same shape pi and Claude
//! Code use): a skill is a directory containing a `SKILL.md` with YAML-ish
//! frontmatter (`name`, `description`) + a markdown body of instructions.
//! Progressive disclosure — only the name + description sit in the system
//! prompt; the full body loads on demand. The model `read`s the SKILL.md when
//! it wants to use one (no bespoke tool), and users can force a load with
//! `/skill <name>`.
//!
//! Locations (first match wins on name collisions; user > project):
//!   - user:    ~/.focketcode/skills/<name>/SKILL.md
//!   - project: .focketcode/skills/<name>/SKILL.md  (in cwd and ancestor
//!              directories up to the git root, or home when not in a repo)

use crate::config::get_config_dir;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Where a skill was discovered (affects precedence + display only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkillSource {
    User,
    Project,
}

impl SkillSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            SkillSource::User => "user",
            SkillSource::Project => "project",
        }
    }
}

/// A discovered skill: metadata only — the body is read on demand.
#[derive(Clone, Debug)]
pub struct Skill {
    pub name: String,
    pub description: String,
    /// Absolute path to the SKILL.md file.
    pub file: PathBuf,
    /// Absolute path to the skill's directory (its base dir).
    pub dir: PathBuf,
    pub source: SkillSource,
}

/// Lookup result for `/skill <query>`: a match, an ambiguity, or nothing.
#[derive(Clone, Debug)]
pub enum SkillMatch {
    Found(Skill),
    Ambiguous(Vec<String>),
    None,
}

/// Where user-level (global) skills live, next to config + sessions.
pub fn get_user_skills_dir() -> PathBuf {
    get_config_dir().join("skills")
}

/// Parse a leading `---\n...\n---` frontmatter fence. Returns the parsed
/// scalars (string values only) and the body after the fence. Lenient: a
/// missing/malformed fence yields an empty record and the original text.
pub fn parse_frontmatter(md: &str) -> (HashMap<String, String>, String) {
    let re = regex::Regex::new(r"(?s)^---\r?\n(.*?)\r?\n---\r?\n?(.*)$").unwrap();
    let Some(caps) = re.captures(md) else {
        return (HashMap::new(), md.to_string());
    };
    let mut fm = HashMap::new();
    for raw_line in caps[1].split('\n') {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(idx) = line.find(':') else {
            continue;
        };
        let key = line[..idx].trim();
        let mut val = line[idx + 1..].trim().to_string();
        if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            val = val[1..val.len() - 1].to_string();
        }
        if !key.is_empty() {
            fm.insert(key.to_string(), val);
        }
    }
    (fm, caps[2].to_string())
}

/// Validate a skill name per the standard (1-64 chars, lowercase/hyphens).
pub fn is_valid_skill_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && regex::Regex::new(r"^[a-z0-9]+(-[a-z0-9]+)*$")
            .unwrap()
            .is_match(name)
}

/// Load a single skill from a directory (expects `<dir>/SKILL.md`).
fn load_one(skill_dir: &Path, source: SkillSource) -> Option<Skill> {
    let file = skill_dir.join("SKILL.md");
    let raw = std::fs::read_to_string(&file).ok()?;
    let (fm, body) = parse_frontmatter(&raw);
    let name = fm
        .get("name")
        .cloned()
        .unwrap_or_else(|| {
            skill_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        })
        .trim()
        .to_string();
    let mut description = fm
        .get("description")
        .cloned()
        .unwrap_or_default()
        .trim()
        .to_string();
    if description.is_empty() {
        // Fall back to the first non-empty markdown line (heading text stripped).
        description = body
            .split('\n')
            .map(|l| l.trim_start_matches('#').trim_start().trim().to_string())
            .find(|l| !l.is_empty())
            .unwrap_or_default();
    }
    if !is_valid_skill_name(&name) || description.is_empty() {
        return None;
    }
    Some(Skill {
        name,
        description,
        file,
        dir: skill_dir.to_path_buf(),
        source,
    })
}

/// Scan a skills directory; return loaded skills (invalid entries skipped).
fn load_dir(base: &Path, source: SkillSource) -> Vec<Skill> {
    let Ok(rd) = std::fs::read_dir(base) else {
        return vec![];
    };
    let mut skills = vec![];
    for entry in rd.flatten() {
        let full = entry.path();
        if !full.is_dir() {
            continue;
        }
        if let Some(skill) = load_one(&full, source) {
            skills.push(skill);
        }
    }
    skills
}

/// Walk from cwd up to the git repo root (or home), returning every existing
/// `.focketcode/skills` directory. Shallowest-first so deeper (closer to cwd)
/// skills win on name collisions (they're added last in loadSkills).
fn get_project_skills_dirs(cwd: &str) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = vec![];
    let home = dirs::home_dir().unwrap_or_default();
    let mut dir = PathBuf::from(cwd.trim_end_matches('/'));
    loop {
        roots.push(dir.join(".focketcode").join("skills"));
        if dir.join(".git").exists() {
            break; // git root is the ceiling
        }
        if dir == home {
            break;
        }
        let Some(parent) = dir.parent().map(|p| p.to_path_buf()) else {
            break;
        };
        if parent == dir {
            break;
        }
        dir = parent;
    }
    roots.into_iter().filter(|d| d.exists()).collect()
}

/// Discover all skills for a cwd: user-level first (precedence), then project
/// ancestors shallow→deep. First match wins on name collisions.
pub fn load_skills(cwd: &str) -> Vec<Skill> {
    let mut out: Vec<Skill> = vec![];
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut add = |s: Skill| {
        if seen.contains(&s.name) {
            return;
        }
        seen.insert(s.name.clone());
        out.push(s);
    };
    for s in load_dir(&get_user_skills_dir(), SkillSource::User) {
        add(s);
    }
    for dir in get_project_skills_dirs(cwd) {
        for s in load_dir(&dir, SkillSource::Project) {
            add(s);
        }
    }
    out
}

/// Read a skill's full instruction body (frontmatter stripped).
pub fn read_skill_body(skill: &Skill) -> String {
    std::fs::read_to_string(&skill.file)
        .map(|raw| parse_frontmatter(&raw).1.trim().to_string())
        .unwrap_or_default()
}

/// Resolve `/skill <query>`: exact name match, else a unique name prefix.
pub fn find_skill(skills: &[Skill], query: &str) -> SkillMatch {
    let q = query.trim();
    if q.is_empty() {
        return SkillMatch::None;
    }
    if let Some(exact) = skills.iter().find(|s| s.name == q) {
        return SkillMatch::Found(exact.clone());
    }
    let prefix: Vec<&Skill> = skills.iter().filter(|s| s.name.starts_with(q)).collect();
    match prefix.len() {
        1 => SkillMatch::Found(prefix[0].clone()),
        n if n > 1 => SkillMatch::Ambiguous(prefix.iter().map(|s| s.name.clone()).collect()),
        _ => SkillMatch::None,
    }
}

/// The block appended to the system prompt (progressive disclosure). Lists only
/// name + description + file path; the model `read`s the SKILL.md to use one.
pub fn format_skill_listing(skills: &[Skill]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let lines: Vec<String> = skills
        .iter()
        .map(|s| {
            format!(
                "- {}: {} (read {} to load it)",
                s.name,
                s.description,
                s.file.display()
            )
        })
        .collect();
    format!(
        "\n## Skills\nSpecialised skill packs are available. When a task clearly matches one,\n\
         `read` its SKILL.md to load the full instructions, then follow them. Reference\n\
         any bundled scripts/assets via paths relative to the skill's directory.\n\n{}",
        lines.join("\n")
    )
}
