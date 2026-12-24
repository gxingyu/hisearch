"""Score one rollout per question against the local test split."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2] / "data"
TEST_SIZE = 3125


def score(test, rollouts):
    with test.open() as stream:
        questions = {r["id"]: r for r in map(json.loads, stream)}
    if len(questions) != TEST_SIZE:
        raise ValueError("Expected the complete test split")
    scores = defaultdict(list)
    calls = shell = 0
    em = defaultdict(list)
    with rollouts.open() as stream:
        for row in map(json.loads, stream):
            qid = row["gts"]["qid"]
            if qid not in questions:
                raise ValueError(f"Unexpected or duplicate test ID {qid}")
            q = questions.pop(qid)
            if row["gts"]["golden_answers"] != q["golden_answers"]:
                raise ValueError(f"Answer mismatch for {qid}")
            scores[q["source"]].append(row["reward/f1"] * 100)
            em[q["source"]].append(100 * row["reward/em"])
            shell += row["tool_usage/count/shell"]
            calls += row.get("tool_usage/count/bm25_search", 0) + sum(
                row[f"tool_usage/count/{tool}"] for tool in ("dense_search", "shell")
            )
    if questions or len(scores) != 7:
        raise ValueError(
            "Expected one rollout per question across all seven benchmarks"
        )
    for source, values in sorted(scores.items()):
        print(f"{source:<20} {len(values):4d}   F1 {mean(values):.2f}")
    print(f"Macro F1 {mean(map(mean, scores.values())):.2f}")
    print(f"Macro EM {mean(map(mean, em.values())):.2f}")
    print(f"Shell per question {shell / TEST_SIZE:.3f}")
    print(f"Calls per question {calls / TEST_SIZE:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument(
        "--score", type=Path, required=True, metavar="TEST_ROLLOUT_JSONL"
    )
    args = parser.parse_args()
    score(args.data_dir / "test.jsonl", args.score)
