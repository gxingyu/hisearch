# HiSearch experiments

Run from the repository root after [preparing the data and retrieval service](../README.md#data-preparation). Set `HISEARCH_MODEL_PATH` to the pretrained backbone for training or the exported local policy for evaluation. Leave `HISEARCH_OUTPUT_DIR` unset for sweeps so each run gets a separate directory. Each training command launches one 120-update run. The sweep scripts launch runs sequentially. Adding `--check-config` checks configuration composition without training.

## Retrieval and reward baselines

| Comparison | Command |
|---|---|
| Dense only | `bash scripts/train_4b.sh --tools dense` |
| Shell only | `bash scripts/train_4b.sh --tools shell` |
| Dense + BM25 | `bash scripts/train_4b.sh --tools bm25` |
| Dense + Shell, outcome reward | `bash scripts/train_4b.sh --reward outcome` |
| Dense + Shell, call penalty | `bash scripts/train_4b.sh --reward penalty` |

Use the same `--tools` value at evaluation. The penalty subtracts 0.02 per executed retrieval from a valid training answer's F1. Evaluation always reports raw answer scores. [The baseline sweep](baselines/run.sh) includes the outcome variants of the single-tool and BM25 runs.

For BM25, install a JDK and curl. Run `bash experiments/baselines/bm25.sh build` once, then leave `bash experiments/baselines/bm25.sh serve` running on the policy host. The [Lucene 8.11.4 implementation](baselines/PassageBM25.java) indexes title and body together. It uses StandardAnalyzer, OR matching, k1 = 0.9, b = 0.4 and three results per query. It reuses the same passage IDs as Dense.

## Rubric ablations

[The ablation sweep](ablations/run.sh) removes one criterion from the reward at a time and includes the outcome-only comparison. The example below drops search termination while retaining the four other criteria.

```bash
bash scripts/train_4b.sh --omit evidence_stopping
```

## Inference-time routing

[The routing sweep](routing/run.sh) evaluates one fixed policy under learned routing, Dense only, Repeat-3, Repeat-2, Fixed-Step, Alternating and Random. Each rule leaves the decision to answer with the policy. When the policy requests retrieval, the rule selects the tool and the model regenerates its arguments. Repeat rules count passage IDs seen before the last Dense response. Fixed-Step uses Shell for the third call. For Random, set the Shell sampling probability with `--shell-fraction`. Use the fraction of Shell calls from the learned policy on the same evaluation set. Average the metrics across seeds 17, 29 and 43.

```bash
bash scripts/evaluate.sh --model 4b --routing repeat-3
bash scripts/evaluate.sh --model 4b --routing random --seed 17
```

## Efficiency

The retriever can stage a restricted Linux runtime on a supported local block device with cgroup controls. Set `LOCAL_DIR` to an existing private local directory with room for the corpus and shards. CUDA search also requires a CUDA compiler. The policy and daemon must use the same corpus snapshot.

```bash
runtime=$(python -m hisearch.retrieval.shell.local_runtime data/wiki_18_corpus/wiki_corpus.jsonl --parent "$LOCAL_DIR")
export HISEARCH_SEARCH_JAIL="$runtime/jail"
export HISEARCH_CORPUS_ROOT="$runtime/corpus"
export HISEARCH_SEARCH_SHARD_DIR="$runtime/corpus/.hisearch_shards_32"
export HISEARCH_SEARCH_REQUIRE_GUARD=1
export HISEARCH_SEARCH_GPUS=0,1,2,3,4,5,6,7
```

The launcher starts the daemon. To compare CPU and GPU search, use a trusted JSONL log containing a `command` field per line. The [replay tool](../hisearch/retrieval/shell/benchmark.py) compares output hashes, sizes and exit codes.

```bash
bash experiments/efficiency/run.sh --log "$RUN/search_engine.jsonl" \
  --shard-dir "$HISEARCH_SEARCH_SHARD_DIR" --corpus "$HISEARCH_CORPUS_ROOT/wiki_corpus.jsonl" \
  --queries 4096 --gpu-devices "$HISEARCH_SEARCH_GPUS" --output replay.json
```

For grading, compare the default streaming setup with `bash scripts/train_4b.sh --batch-grading`. Compare the trainer's `timing_s/rubric_wait` and step times with the same policy, grader and question batches.

## CPU checks

```bash
export PYTHONPATH="$PWD:$PWD/third_party/verl:${PYTHONPATH:-}"
python -m unittest discover -s tests
python -m unittest discover -s hisearch/retrieval/shell/tests
```
