#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
for criterion in information_need observation_scope evidence_linkage search_recovery evidence_stopping; do
    bash scripts/train_4b.sh --omit "$criterion" "$@"
done
bash scripts/train_4b.sh --reward outcome "$@"
