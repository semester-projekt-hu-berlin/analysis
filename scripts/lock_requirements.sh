#!/usr/bin/env bash
# Compiles the requirements*.in files into the hashed requirements*.txt locks (for the GitHub runners:
# Linux, Python 3.12). Run after changing a .in file: scripts/lock_requirements.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for name in requirements requirements-flair requirements-jobs requirements-dev; do
  uv pip compile "$name.in" -o "$name.txt" --generate-hashes --python-version 3.12 --python-platform linux \
    --override uv-overrides.txt --custom-compile-command scripts/lock_requirements.sh --quiet
done
