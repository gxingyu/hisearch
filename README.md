<div align="center">

# HiSearch

**Training Adaptive Hybrid Search Agent via Rubric-Guided RL**

[Models and datasets](https://huggingface.co/collections/guosss/training-adaptive-hybrid-search-agent-via-rubric-guided-rl-6b2c9b67451c714322c4c08f) · [Quick start](#quick-start) · [Training](#training) · [Evaluation](#evaluation) · [Experiments](#experiments)

</div>

HiSearch learns when to retrieve, which tool to use, and when the evidence is sufficient to answer. A single policy can query a dense index, search the full Wikipedia corpus with shell commands, or inspect passages from an earlier dense search. Both tools share a budget of five calls per question.

[![Figure 2. HiSearch interacts with a shared corpus, grades five trajectories per question and updates the search policy with GRPO.](assets/hisearch-fig2.png)](assets/hisearch-fig2.pdf)

- **Hybrid search** combines the top three results from a frozen E5 retriever with lexical search and filtering over Wiki18.
- **Rubric-guided RL** rewards a correct answer and five aspects of the search process. A shared mask keeps rewards comparable within each question.
- **Efficient training** overlaps trajectory grading with rollout generation. A CUDA index accelerates supported shell pipelines, with a CPU executor for the remaining operations.

## Main results

Tables 2 and 7 report token F1 on seven benchmarks. Avg. gives each benchmark equal weight. Calls/Q counts both tools across all 3,125 test questions.

| Checkpoint | NQ | HotpotQA | TriviaQA | PopQA | 2Wiki | MuSiQue | Bamboogle | Macro F1 | Calls per question |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| [Qwen3.5-4B](https://huggingface.co/guosss/HiSearch-Qwen3.5-4B) | 51.75 | 63.10 | 75.78 | 57.54 | 57.22 | 34.22 | 62.37 | **57.43** | **2.75** |
| [Qwen3.5-9B](https://huggingface.co/guosss/HiSearch-Qwen3.5-9B) | 51.47 | 63.75 | 78.31 | 56.24 | 57.72 | 35.53 | 69.52 | **58.93** | **3.08** |

## Models and datasets

| Model | Pretrained backbone | Released policy |
|---|---|---|
| HiSearch-4B | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | [Download 4B](https://huggingface.co/guosss/HiSearch-Qwen3.5-4B) |
| HiSearch-9B | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | [Download 9B](https://huggingface.co/guosss/HiSearch-Qwen3.5-9B) |

The [HiSearch dataset](https://huggingface.co/datasets/guosss/HiSearch-Data) provides three splits.

| Split | Questions | Coverage |
|---|---:|---|
| Training | 169,615 | Natural Questions and HotpotQA |
| Validation | 1,000 | 500 questions from each training domain |
| Test | 3,125 | 500 each from NQ, HotpotQA, TriviaQA, PopQA, 2WikiMultiHopQA and MuSiQue, plus 125 from Bamboogle |

## Installation

The policy uses Python 3.12, PyTorch 2.10 and vLLM 0.17 on Linux. The launchers target one node with eight GPUs and tensor parallelism of two. Run the commands from the repository root. Dense retrieval has a separate environment and can run on a separate machine.

<details>
<summary>Install the policy environment</summary>

The compiled kernels and the Qwen3.5 Transformers build require an ordered installation. [requirements.txt](requirements.txt) lists the reference versions.

```bash
conda create -n hisearch python=3.12 -y
conda activate hisearch
conda install -c conda-forge cuda-toolkit=12.8 \
  gxx_linux-64=12 gcc_linux-64=12 ripgrep -y
export CUDA_HOME="$CONDA_PREFIX"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"

python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install psutil packaging ninja wheel setuptools
MAX_JOBS=4 python -m pip install flash-attn==2.8.3 causal-conv1d==1.6.1 --no-build-isolation
python -m pip install flash-linear-attention==0.4.2

# Let vLLM establish its dependency tree before the pinned transformers build.
python -m pip install vllm==0.17.0
python -m pip install tensordict==0.12.2 ray==2.54.0 accelerate deepspeed peft \
  datasets hydra-core omegaconf codetiming dill einops pyarrow pandas wandb \
  sentencepiece tensorboard pylatexenc latex2sympy2_extended math_verify \
  torchdata flashinfer-python httpx
python -m pip install --no-deps \
  huggingface_hub==1.8.0 tokenizers==0.22.2 safetensors==0.7.0
python -m pip install --no-deps \
  'transformers @ git+https://github.com/huggingface/transformers.git@f048e845684894fe60440bb8506f26ffaf7b69ac'

export PYTHONPATH="$PWD:$PWD/third_party/verl:${PYTHONPATH:-}"
```

</details>

## Data preparation

The training and test environments use the same 21,015,324 Wiki18 passages. The index setup uses [uv](https://github.com/astral-sh/uv) to install the dense retriever dependencies and prepares the frozen E5-base-v2 encoder, FAISS index and passage offsets.

```bash
bash scripts/download_data.sh
bash scripts/prepare_corpus.sh
git clone https://github.com/PeterGriffinJin/Search-R1.git ../Search-R1
bash scripts/build_index.sh
bash scripts/start_retriever.sh
```

Leave the service running. The default endpoint is `http://127.0.0.1:8000/retrieve`. For a separate retriever host, set `HISEARCH_DENSE_URL` in the policy environment and keep an identical corpus and offset manifest on the policy host.

**Shell execution** processes model-generated commands. Use a dedicated, isolated environment with no unrelated files or credentials. See the [restricted search setup](experiments/README.md#efficiency) for resource isolation and CUDA acceleration.

## Quick start

In a second terminal, activate the policy environment and download one of the released checkpoints. This example runs the first question in Appendix E with the same retrieval loop used for evaluation.

```bash
conda activate hisearch
hf download guosss/HiSearch-Qwen3.5-4B --local-dir models/HiSearch-Qwen3.5-4B
bash scripts/inference.sh --model 4b --question "Who played Clayton Farlowe in Dallas?"
```

See [four examples](examples/search_examples.jsonl) for cases involving early stopping, repeated passages, evidence across tools and search recovery. To inspect the configuration without a model or any running services, add `--check-config` to a training, inference or evaluation command.

## Training

The [4B](configs/hisearch_4b.yaml) and [9B](configs/hisearch_9b.yaml) recipes implement the paper's training protocol in [Appendix A](configs/grpo.yaml). Each starts directly from pretrained Qwen3.5 weights and uses 120 GRPO updates, 128 questions per update, five trajectories per question, a learning rate of 1e-6 after ten warmup updates and a KL coefficient of 0.001.

The grader receives the question and the events visible to the policy. It scores [five fixed criteria](hisearch/rubric/criteria.json) covering information need, observation scope, evidence grounding, search recovery and search termination. Each unmasked pass adds 0.1 to answer F1. Invalid answers earn −1. An uncertain or inapplicable judgment masks the criterion for the group. Grading failures after retries are excluded, and a group needs at least two retained trajectories.

The paper uses DeepSeek V4.1 Flash during training. Configure a compatible endpoint supporting structured JSON responses and use its deployed model ID. The [policy prompt](hisearch/prompts/policy.txt) and [grading prompt](hisearch/prompts/grader.txt) correspond to Appendices A.6 and A.7.

```bash
cp .env.example .env
# Fill in the endpoint, served model ID and key in .env before continuing.
set -a
source .env
set +a

hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B
bash scripts/train_4b.sh
```

For the larger backbone, run the following commands on a free training node.

```bash
hf download Qwen/Qwen3.5-9B --local-dir models/Qwen3.5-9B
bash scripts/train_9b.sh
```

The trainer saves updates 40, 80 and 120. It selects the highest mean validation F1 across NQ and HotpotQA, retaining the earlier update on ties. To export a run, set `RUN` to the printed output directory and run `bash scripts/export.sh "$RUN/best_checkpoint" models/my-hisearch`.

## Evaluation

Evaluation uses greedy decoding with no grader. Run either command after preparing the corresponding policy and retrieval environment.

```bash
bash scripts/evaluate.sh --model 4b

hf download guosss/HiSearch-Qwen3.5-9B --local-dir models/HiSearch-Qwen3.5-9B
bash scripts/evaluate.sh --model 9b
```

Set `HISEARCH_MODEL_PATH` to evaluate a local export. The [scorer](hisearch/evaluation/data.py) checks every test ID and answer list before reporting benchmark F1, macro F1, exact match and calls per question. To rescore a saved evaluation, run `python -m hisearch.evaluation.data --score "$RUN/val_rollouts/0.jsonl"`.

## Experiments

The [experiment guide](experiments/README.md) covers the single-tool and BM25 baselines, outcome and call-penalty rewards, rubric ablations, routing rules and efficiency measurements.

## Acknowledgements

HiSearch builds on [GrepSeek](https://github.com/alirezasalemi7/grepseek), [verl](https://github.com/volcengine/verl) and [Search-R1](https://github.com/PeterGriffinJin/Search-R1).

## License

The source code is distributed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
