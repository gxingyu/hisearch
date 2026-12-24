#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../.."
dir="${HISEARCH_BM25_DIR:-$PWD/data/bm25}"
port="${HISEARCH_BM25_PORT:-18224}"
case "${1:-}" in
  build)
    if [[ -e "$dir/index" ]]; then echo "Index directory already exists" >&2; exit 1; fi
    mkdir -p "$dir/lib"
    for jar in lucene-core lucene-analyzers-common; do
      curl -fLsS "https://repo.maven.apache.org/maven2/org/apache/lucene/$jar/8.11.4/$jar-8.11.4.jar" -o "$dir/lib/$jar.jar"
    done
    javac -cp "$dir/lib/*" -d "$dir/lib" experiments/baselines/PassageBM25.java
    python - "${HISEARCH_CORPUS_ROOT:-data/wiki_18_corpus}/wiki_corpus.jsonl" <<'PY' | java -Xmx8g -cp "$dir/lib/*:$dir/lib" PassageBM25 build "$dir/index"
import sys, json, base64
with open(sys.argv[1]) as stream:
    for line in stream:
        row=json.loads(line)
        text=row["contents"]
        if row.get("title") and not text.startswith(row["title"]):
            text=row["title"]+"\n"+text
        print(str(int(row["id"]))+"\t"+base64.b64encode(text.encode()).decode())
PY
    touch "$dir/ready"
    ;;
  serve)
    test -f "$dir/ready"
    exec java -Xmx8g -cp "$dir/lib/*:$dir/lib" PassageBM25 serve "$dir/index" "$port"
    ;;
  *) echo "Usage: bash $0 build|serve" >&2; exit 2;;
esac
