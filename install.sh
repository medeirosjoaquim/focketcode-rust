#!/usr/bin/env bash
# Interactive installer for the `focket` binary.
#
# Usage:
#   ./install.sh                    # prompts for the install folder
#   ./install.sh /some/dir          # non-interactive: install into /some/dir
#   INSTALL_DIR=/some/dir ./install.sh
set -euo pipefail

DEFAULT_DIR="$HOME/.local/bin"
TARGET_DIR="${1:-${INSTALL_DIR:-}}"

if [ -z "$TARGET_DIR" ]; then
  if [ -t 0 ]; then
    read -r -p "Install folder [$DEFAULT_DIR]: " TARGET_DIR
    TARGET_DIR="${TARGET_DIR:-$DEFAULT_DIR}"
  else
    # No TTY (piped/CI) and no explicit dir: fall back to the default.
    TARGET_DIR="$DEFAULT_DIR"
  fi
fi

# `read` does not expand a leading ~, do it manually.
TARGET_DIR="${TARGET_DIR/#\~/$HOME}"

echo "Building release binary..."
cargo build --release

mkdir -p "$TARGET_DIR"
install -m 0755 target/release/focket "$TARGET_DIR/focket"

echo "Installed: $TARGET_DIR/focket"

case ":$PATH:" in
  *":$TARGET_DIR:"*) ;;
  *)
    echo "NOTE: $TARGET_DIR is not on your PATH. Add it with:"
    echo "  export PATH=\"$TARGET_DIR:\$PATH\""
    ;;
esac
