#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
export PYTHONPATH="$PWD:$PWD/third_party/verl:${PYTHONPATH:-}"
exec python hisearch/retrieval/dense/download_corpus.py --dest data/wiki_18_corpus "$@"
