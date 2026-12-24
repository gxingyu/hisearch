#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export PYTHONPATH="$PWD:$PWD/third_party/verl:${PYTHONPATH:-}"
exec python -m hisearch.training.launch train --model 9b "$@"
