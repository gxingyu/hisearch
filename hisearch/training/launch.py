"""Run a paper configuration from the project root."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from experiments.routing.rules import RULES
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/rl/hisearch"


def configure(args):
    training = args.action == "train"
    size = args.model.upper()
    env = os.environ
    name = f"hisearch-{size}-{args.action}-{time.time_ns()}"
    env.update(
        HISEARCH_ROOT=str(ROOT),
        NPROC="8",
        RAY_ADDRESS="local",
        HISEARCH_EXPERIMENT_NAME=name,
        HISEARCH_CONFIG=f"hisearch_{size.lower()}" if training else "evaluation",
    )
    output = Path(
        env.setdefault("HISEARCH_OUTPUT_DIR", str(ROOT / "checkpoints" / name))
    ).resolve()
    env["HISEARCH_OUTPUT_DIR"] = str(output)
    model = ("Qwen3.5-" if training else "HiSearch-Qwen3.5-") + size
    env.setdefault("HISEARCH_MODEL_PATH", str(ROOT / "models" / model))
    env.setdefault("HISEARCH_TRAIN_FILES", str(DATA / "train.jsonl"))
    env.setdefault(
        "HISEARCH_VAL_FILES",
        str(DATA / ("validation.jsonl" if training else "test.jsonl")),
    )
    overrides = [
        f"hydra.searchpath=[file://{ROOT}/third_party/verl/verl/trainer/config]"
    ]
    if args.action == "inference":
        if not args.question or not args.question.strip():
            raise ValueError("Supply --question for inference")
        env["HISEARCH_VAL_FILES"] = env["HISEARCH_TRAIN_FILES"] = str(
            output / "question.jsonl"
        )
        overrides += ["data.answerable_only=false", "data.val_batch_size=1"]
    if args.routing != "learned":
        if training or args.tools != "hybrid" or not 0 <= args.shell_fraction <= 1:
            raise ValueError(
                "Routing requires hybrid evaluation and a probability in [0,1]"
            )
        overrides.append(
            f"actor_rollout_ref.rollout.agent.agent_loop_config_path={output}/routing.yaml"
        )
    if args.tools != "hybrid":
        overrides.extend(
            [
                f"actor_rollout_ref.rollout.multi_turn.tool_config_path={ROOT}/configs/{args.tools}.yaml",
                f"data.system_prompt_path={ROOT}/hisearch/prompts/{args.tools}.txt",
            ]
        )
    if args.reward != "rubric":
        overrides.append("algorithm.rubric.enabled=false")
        if args.reward == "penalty":
            overrides.append("custom_reward_function.reward_kwargs.call_penalty=0.02")
    if args.omit:
        if not training or args.reward != "rubric":
            raise ValueError("Ablations require rubric training")
        overrides.append(f"algorithm.rubric.omit={args.omit}")
    if args.batch_grading:
        overrides.append("algorithm.rubric.streaming=false")
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = compose(config_name=env["HISEARCH_CONFIG"], overrides=overrides)
    from hisearch.rubric.controller import validate_training_configuration

    validate_training_configuration(cfg)
    return cfg, output, overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate", "inference"])
    parser.add_argument("--model", choices=["4b", "9b"], type=str.lower, default="4b")
    parser.add_argument("--question")
    parser.add_argument("--routing", choices=RULES, default="learned")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shell-fraction", type=float, default=902 / 8602)
    parser.add_argument(
        "--tools", choices=["hybrid", "dense", "shell", "bm25"], default="hybrid"
    )
    parser.add_argument(
        "--reward", choices=["rubric", "outcome", "penalty"], default="rubric"
    )
    criteria = json.loads((ROOT / "hisearch/rubric/criteria.json").read_text())[
        "rubrics"
    ]
    parser.add_argument("--omit", choices=[x["id"] for x in criteria])
    parser.add_argument("--batch-grading", action="store_true")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Compose and validate without starting any services",
    )
    args = parser.parse_args()
    cfg, out, overrides = configure(args)
    loop = OmegaConf.load(ROOT / "configs/agent.yaml")
    if args.routing != "learned":
        loop[0].update(
            {
                "_target_": "experiments.routing.agent.RoutingAgent",
                "rule": args.routing,
                "seed": args.seed,
                "shell_fraction": args.shell_fraction,
            }
        )
    if args.check_config:
        print(OmegaConf.to_yaml(cfg, resolve=False))
        return
    a = cfg.actor_rollout_ref
    if cfg.algorithm.rubric.enabled and not os.getenv("HISEARCH_RUBRIC_API_KEY"):
        parser.error("Set HISEARCH_RUBRIC_API_KEY for the grading endpoint")
    for f in [
        a.model.path + "/config.json",
        cfg.data.system_prompt_path,
        a.rollout.multi_turn.tool_config_path,
        str(ROOT / "configs/agent.yaml"),
        cfg.custom_reward_function.path,
    ]:
        if not Path(f).is_file():
            parser.error(f"Missing {f}")
    if args.action != "inference":
        for f in [cfg.data.train_files, cfg.data.val_files]:
            if not Path(f).is_file():
                parser.error(f"Missing {f}")
    out.mkdir(parents=True, exist_ok=False)
    if args.routing != "learned":
        OmegaConf.save(loop, out / "routing.yaml")
    if args.action == "inference":
        row = dict(
            id="example", source="example", question=args.question, golden_answers=[]
        )
        (out / "question.jsonl").write_text(json.dumps(row) + "\n")
    print(f"Output directory {out}", flush=True)
    subprocess.run(
        ["bash", "hisearch/training/run.sh", *overrides], cwd=ROOT, check=True
    )
    if args.action == "evaluate":
        from hisearch.evaluation.data import score

        score(Path(cfg.data.val_files), out / "val_rollouts/0.jsonl")
    elif args.action == "inference":
        with (out / "val_rollouts/0.jsonl").open() as stream:
            print(json.loads(next(stream))["output"])


if __name__ == "__main__":
    main()
