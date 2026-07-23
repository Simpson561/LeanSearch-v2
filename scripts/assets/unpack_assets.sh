#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

ARCHIVE=""
DEST_DIR=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --archive) ARCHIVE="$2"; shift 2 ;;
    --dest-dir) DEST_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$ARCHIVE" || -z "$DEST_DIR" ]]; then
  echo "--archive and --dest-dir are required" >&2
  exit 2
fi

if [[ "$ARCHIVE" == *.tar.zst ]]; then
  cmd=(tar -I zstd -xf "$ARCHIVE" -C "$DEST_DIR")
else
  cmd=(tar -xzf "$ARCHIVE" -C "$DEST_DIR")
fi

printf '+ %q ' mkdir -p "$DEST_DIR"
printf '\n'
printf '+ %q ' "${cmd[@]}"
printf '\n'
if [[ "$DRY_RUN" != "1" ]]; then
  mkdir -p "$DEST_DIR"
  "${cmd[@]}"
fi
