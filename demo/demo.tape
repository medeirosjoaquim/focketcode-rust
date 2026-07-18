# focketcode-rs — README demo
#
# Renders demo/focketcode.gif — a short screencast of the offline (`fake`)
# provider driving the real tool loop (no API key needed).
#
# Reproduce from the repo root:
#   cargo install --path .          # puts `focket` on PATH (once)
#   vhs demo/demo.tape
#
# Requires: vhs (https://github.com/charmbracelet/vhs) and a monospace font.
# The committed GIF was rendered with the "Hack" font + "Catppuccin Mocha".

Output "demo/focketcode.gif"

Require focket

Set Theme "Catppuccin Mocha"
Set FontFamily "Hack"
Set FontSize 15
Set Width 1100
Set Height 600
Set Padding 18
Set TypingSpeed 0.04
Set Shell "bash"

# --- hermetic setup (not recorded): clean prompt, throwaway config/session, cd
Hide
Type "export PS1='❯ '"
Enter
Type "export FOCKETCODE_CONFIG_DIR=/tmp/focketcode-demo-cfg"
Enter
Type "export FOCKETCODE_SESSION_DIR=/tmp/focketcode-demo-sess"
Enter
Type "cd demo/project && clear"
Enter
Show

Sleep 600ms

# --- launch focket (offline fake provider, no API key needed) --------------
Type "focket --provider fake"
Enter

Sleep 2200ms

# --- turn 1: list files ----------------------------------------------------
Type "list the files in this project"
Enter
Sleep 4200ms

# --- turn 2: read a file ---------------------------------------------------
Type "read notes.md"
Enter
Sleep 4200ms

# --- done ------------------------------------------------------------------
Type "/quit"
Enter
Sleep 1200ms
