//! Turn-completion guard.
//!
//! Coding models (notably GLM) sometimes end a turn mid-task — narrating the
//! next step ("Now I'll write main.js…") without actually calling the tool, or
//! stopping when the per-turn tool budget is hit. The agent loop correctly ends
//! when no tool is requested, so the task is left half-done.
//!
//! "Keep going until it's actually done" must be reliable, not a guess at
//! whether prose sounds finished — and it must NOT depend on the model
//! following an instruction (GLM, for one, ignores a "emit this marker when
//! done" request). So [`needs_continuation`] keys off signals that are true
//! regardless of the model's cooperation:
//!
//!   - **Incomplete todos** — the model's OWN declared plan (via the `todo`
//!     tool) still has unfinished items. The strongest "not done" signal.
//!   - **Tool-budget exhaustion** — the turn was cut off at the per-turn tool
//!     cap mid-work, not by a natural stop.
//!
//! When either holds after a tool-using turn (and we're under
//! [`MAX_CONTINUATIONS`]), reset the budget, inject [`CONTINUE_NUDGE`], and run
//! again. A pure-answer turn (no tools) is never nudged. The optional
//! [`COMPLETION_MARKER`] lets a cooperative model stop early explicitly; it is
//! stripped from both the live stream ([`MarkerStripper`]) and the stored
//! transcript ([`strip_marker`]) so it is never shown or replayed.

/// Sentinel the model appends when (and only when) the task is fully done.
/// Distinctive enough to never collide with real output.
pub const COMPLETION_MARKER: &str = "<<TASK_COMPLETE>>";

/// Hard cap on automatic continuations per user turn — the backstop against a
/// model that never emits the marker.
pub const MAX_CONTINUATIONS: usize = 6;

/// The internal nudge injected as a user turn when a turn stalled without the
/// marker. Also re-teaches the protocol in case the model forgot it.
pub const CONTINUE_NUDGE: &str = "Continue — the task is not finished. Do the work you described \
using tools; do not just describe it. When, and only when, everything the user asked for is fully \
implemented and verified, end your reply with <<TASK_COMPLETE>> on its own line.";

/// True if `text` contains the completion marker.
pub fn has_marker(text: &str) -> bool {
    text.contains(COMPLETION_MARKER)
}

/// Remove every marker occurrence and tidy trailing whitespace (for the stored
/// transcript / returned text).
pub fn strip_marker(text: &str) -> String {
    text.replace(COMPLETION_MARKER, "").trim_end().to_string()
}

/// Decide whether a just-finished turn should auto-continue.
///
/// Continues only on a RELIABLE incompleteness signal — unfinished todos, or
/// the tool budget being exhausted mid-work — so a model that simply ended a
/// normal turn (without the optional marker) is NOT nagged. A pure-answer turn
/// (`tool_rounds == 0`) and an explicit completion marker both mean "done".
pub fn needs_continuation(
    tool_rounds: usize,
    max_tool_rounds: usize,
    incomplete_todos: usize,
    final_text: &str,
    continuations: usize,
) -> bool {
    if continuations >= MAX_CONTINUATIONS {
        return false;
    }
    // Pure answer, or the model explicitly signalled completion → done.
    if tool_rounds == 0 || has_marker(final_text) {
        return false;
    }
    // Reliable "still has work" signals.
    incomplete_todos > 0 || tool_rounds >= max_tool_rounds
}

/// Streaming stripper: removes [`COMPLETION_MARKER`] from live text deltas.
/// Holds back only a trailing run that could still become the marker, so the
/// marker never flashes on screen even when split across deltas.
#[derive(Default)]
pub struct MarkerStripper {
    buf: String,
}

/// Length of the longest suffix of `s` that is a strict prefix of `marker`
/// (i.e. `marker[..k]` for some `1 <= k < marker.len()`). That tail must be
/// held back — it might still grow into the full marker.
fn held_suffix_len(s: &str, marker: &str) -> usize {
    let max = marker.len().saturating_sub(1).min(s.len());
    for k in (1..=max).rev() {
        if s.is_char_boundary(s.len() - k) && s[s.len() - k..] == marker[..k] {
            return k;
        }
    }
    0
}

impl MarkerStripper {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a text delta; returns the portion safe to display now (with any
    /// complete marker removed, and any possible-marker tail withheld).
    pub fn push(&mut self, text: &str) -> String {
        self.buf.push_str(text);
        let hold = held_suffix_len(&self.buf, COMPLETION_MARKER);
        let split = self.buf.len() - hold;
        let emit = self.buf[..split].replace(COMPLETION_MARKER, "");
        self.buf = self.buf[split..].to_string();
        emit
    }

    /// Flush the withheld tail at end-of-stream, stripping a trailing marker.
    pub fn finish(&mut self) -> String {
        let tail = std::mem::take(&mut self.buf).replace(COMPLETION_MARKER, "");
        // Trim a trailing blank line the marker left behind.
        tail.trim_end_matches(['\n', '\r', ' ']).to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(deltas: &[&str]) -> String {
        let mut s = MarkerStripper::new();
        let mut out = String::new();
        for d in deltas {
            out.push_str(&s.push(d));
        }
        out.push_str(&s.finish());
        out
    }

    #[test]
    fn passes_through_plain_text() {
        assert_eq!(run(&["hello ", "world"]), "hello world");
    }

    #[test]
    fn strips_marker_at_end_whole() {
        // The marker is removed; the content (with its own trailing newline,
        // already streamed) is preserved.
        let out = run(&["done.\n", COMPLETION_MARKER]);
        assert!(!out.contains("TASK_COMPLETE"), "marker leaked: {out:?}");
        assert_eq!(out.trim(), "done.");
    }

    #[test]
    fn strips_marker_split_across_deltas() {
        let out = run(&["all set\n<<TASK", "_COMP", "LETE>>"]);
        assert!(!out.contains("TASK_COMPLETE"), "marker leaked: {out:?}");
        assert_eq!(out.trim(), "all set");
    }

    #[test]
    fn never_flashes_a_partial_marker() {
        // After feeding a marker prefix, nothing of it may be emitted yet.
        let mut s = MarkerStripper::new();
        let shown = s.push("ok <<TASK_COM");
        assert_eq!(shown, "ok ");
        // Turns out NOT to be the marker — the held text is released.
        let more = s.push("PILER note");
        assert_eq!(more, "<<TASK_COMPILER note");
    }

    #[test]
    fn strips_marker_in_the_middle() {
        assert_eq!(run(&["a<<TASK_COMPLETE>>b"]), "ab");
    }

    #[test]
    fn detection_and_strip_helpers() {
        assert!(has_marker(&format!("x {COMPLETION_MARKER}")));
        assert!(!has_marker("all done"));
        assert_eq!(strip_marker(&format!("done\n{COMPLETION_MARKER}")), "done");
    }

    #[test]
    fn continuation_policy() {
        // Incomplete todos after tool work → continue.
        assert!(needs_continuation(3, 25, 6, "Now main.js —", 0));
        // Tool budget exhausted mid-work → continue.
        assert!(needs_continuation(25, 25, 0, "…", 0));
        // Tool work, no todos left, budget not hit → assume done (no nag).
        assert!(!needs_continuation(3, 25, 0, "All set, the app runs.", 0));
        // Explicit completion marker → stop even with incomplete todos.
        assert!(!needs_continuation(3, 25, 4, &format!("done {COMPLETION_MARKER}"), 0));
        // Pure answer (no tools) → never nag.
        assert!(!needs_continuation(0, 25, 3, "the answer is 42", 0));
        // Cap reached → stop.
        assert!(!needs_continuation(3, 25, 5, "still going", MAX_CONTINUATIONS));
    }
}
