#!/usr/bin/env bash
set -eo pipefail

# Anchor to repo root
cd "$(dirname "$0")"

echo "=== [Setup] Initializing Environment ==="

# 1. Data directories
mkdir -p data/LFQA data/ASQA

# 2. Permissions on execution scripts
chmod +x run_laquer_reproduction.sh run_laquer_extension.sh 2>/dev/null || true

# 3. Python package dependencies
if [ -f "requirements.txt" ]; then
    echo "Installing requirements..."
    pip install -q -r requirements.txt
fi

echo "=== [Setup] Complete ==="