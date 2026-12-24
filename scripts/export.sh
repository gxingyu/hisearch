#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export PYTHONPATH="$PWD:$PWD/third_party/verl:${PYTHONPATH:-}"
: "${1:?Usage: bash scripts/export.sh CHECKPOINT OUTPUT}"
: "${2:?Specify a new output directory}"
test -d "$1/actor/huggingface" || { echo "Missing actor metadata" >&2; exit 1; }
mkdir "$2"
python -m verl.model_merger merge --backend fsdp --local_dir "$1/actor" --target_dir "$2" --trust-remote-code
