#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
for rule in learned dense repeat-3 repeat-2 fixed-step alternating; do
    bash scripts/evaluate.sh --routing "$rule" "$@"
done
for seed in 17 29 43; do
    bash scripts/evaluate.sh --routing random --seed "$seed" "$@"
done
