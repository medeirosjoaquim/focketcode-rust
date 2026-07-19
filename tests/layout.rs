//! Pinned-bottom layout tests: the escape-sequence builders (region setup,
//! input-row echo tracking, teardown). Pure — no TTY needed.
//!
//! With rows=24: the input row is fixed 7 rows above the bottom (room for the
//! live `/` dropdown below it) — row 17. Status (when present) sits at row
//! 16, and the scroll region ends one row above that.

use focketcode_rs::layout::Layout;

#[test]
fn enter_sets_scroll_region_above_status_and_input() {
    let layout = Layout::new(24, 1);
    let seq = layout.enter_seq(Some("STATUS"), 2);
    // Confine scrolling to rows 1..15 (status at 16, input at 17).
    assert!(seq.contains("\x1b[1;15r"), "got: {seq:?}");
    // Status drawn pinned at row 16, prompt at row 17.
    assert!(seq.contains("\x1b[16;1H"), "got: {seq:?}");
    assert!(seq.contains("STATUS"), "got: {seq:?}");
    assert!(seq.contains("\x1b[17;1H"), "got: {seq:?}");
    // Output cursor lands at the region bottom.
    assert!(seq.contains("\x1b[15;1H"), "got: {seq:?}");
    // Pre-turn echo rows cleared (up 2, two line-erases).
    assert!(seq.starts_with("\x1b[2A"), "got: {seq:?}");
    // 2 cleared + status + prompt + 7 blanked dropdown-reserve rows + region row.
    assert_eq!(seq.matches("\x1b[2K").count(), 2 + 1 + 1 + 7 + 1);
}

#[test]
fn enter_without_status_uses_full_region_down_to_input() {
    let layout = Layout::new(24, 0);
    let seq = layout.enter_seq(None, 1);
    assert!(seq.contains("\x1b[1;16r"), "got: {seq:?}");
    assert!(!seq.contains("\x1b[2m"), "got: {seq:?}"); // no status line styled in
}

#[test]
fn exit_drops_region_and_retires_pinned_rows() {
    let layout = Layout::new(24, 1);
    let seq = layout.exit_seq();
    assert!(seq.starts_with("\x1b[r"), "got: {seq:?}");
    assert!(seq.contains("\x1b[16;1H\x1b[2K"), "got: {seq:?}"); // status row
    assert!(seq.contains("\x1b[17;1H\x1b[2K"), "got: {seq:?}"); // prompt row
    assert!(seq.contains("\x1b[24;1H\x1b[2K"), "got: {seq:?}"); // bottom of dropdown reserve
    assert!(seq.ends_with("\x1b[24;1H\n"), "got: {seq:?}");
}

#[test]
fn typed_echo_targets_the_input_row_and_tracks_columns() {
    let mut layout = Layout::new(24, 1);
    let s1 = layout.echo_seq("a");
    assert_eq!(s1, "\x1b7\x1b[17;3Ha\x1b8"); // col 3 = after "❯ "
    let s2 = layout.echo_seq("bc");
    assert_eq!(s2, "\x1b7\x1b[17;4Hbc\x1b8");
}

#[test]
fn backspace_erases_backwards_and_stops_at_prompt_home() {
    let mut layout = Layout::new(24, 1);
    let _ = layout.echo_seq("ab");
    let seq = layout.backspace_seq().unwrap();
    assert_eq!(seq, "\x1b7\x1b[17;4H \x1b8");
    let seq = layout.backspace_seq().unwrap();
    assert_eq!(seq, "\x1b7\x1b[17;3H \x1b8");
    assert!(layout.backspace_seq().is_none()); // at home — prompt protected
}

#[test]
fn commit_clears_input_row_and_restores_prompt() {
    let mut layout = Layout::new(24, 1);
    let _ = layout.echo_seq("hello");
    let seq = layout.commit_seq();
    assert!(seq.contains("\x1b[17;1H\x1b[2K"), "got: {seq:?}");
    assert!(seq.contains("❯"), "got: {seq:?}");
    // Echo resumes at the prompt home.
    assert_eq!(layout.echo_seq("x"), "\x1b7\x1b[17;3Hx\x1b8");
}

#[test]
fn goto_input_and_output_target_the_right_rows() {
    let layout = Layout::new(24, 1);
    assert_eq!(layout.goto_input_seq(), "\x1b[17;1H");
    assert_eq!(layout.goto_output_seq(), "\x1b[15;1H");
}
