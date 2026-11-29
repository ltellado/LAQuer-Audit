#!/usr/bin/env bash
set -eo pipefail

# Anchor execution to the repository root directory
cd "$(dirname "$0")"

# Ensure src is on PYTHONPATH for flat module imports
export PYTHONPATH="src:${PYTHONPATH:-}"

# Forward all CLI arguments directly to the Python reproduction runner
exec python3 -m src.reproduction "$@"