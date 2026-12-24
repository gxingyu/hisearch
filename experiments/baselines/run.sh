#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
for tools in dense shell bm25 hybrid; do
    bash scripts/train_4b.sh --tools "$tools" --reward outcome "$@"
    if [[ "$tools" != hybrid ]]; then
        bash scripts/train_4b.sh --tools "$tools" "$@"
    fi
done
bash scripts/train_4b.sh --reward penalty "$@"
