#!/bin/bash
# Entry point kept for existing callers; the implementation records stage boundaries.
set -eu
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
exec python3 -B "$HERE/run_legacy.py" "$@"
