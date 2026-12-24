"""Small CPU checks for Appendix A and the experiment switches."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from experiments.routing.rules import choose
from hisearch.agent.dataset import NativeHybridDataset
from hisearch.rubric.core import combine_group_rewards
from hisearch.training.launch import configure
from hisearch.training.reward import hisearch_reward


class PaperTests(unittest.TestCase):
    def config(self, **kw):
        args = dict(
            action="train",
            model="4b",
            question="Example?",
            tools="hybrid",
            reward="rubric",
            omit=None,
            batch_grading=False,
            routing="learned",
        )
        args.update(kw)
        with patch.dict(os.environ, {}, clear=True):
            cfg, _, _ = configure(SimpleNamespace(**args))
            from omegaconf import OmegaConf

            return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))

    def test_paper_recipes(self):
        for size in ("4b", "9b"):
            c = self.config(model=size)
            self.assertTrue(
                c.actor_rollout_ref.model.path.endswith("Qwen3.5-" + size.upper())
            )
            self.assertEqual(c.trainer.total_training_steps, 120)
            self.assertEqual(c.trainer.test_freq, 40)
            self.assertTrue(c.trainer.best_checkpoint.enable)
            self.assertTrue(
                c.algorithm.rubric.enabled
                and c.algorithm.rubric.fixed
                and c.algorithm.rubric.streaming
            )
            self.assertEqual(c.algorithm.rubric.judge.max_tokens, 512)
            self.assertEqual(c.data.train_batch_size, 128)
            self.assertEqual(c.actor_rollout_ref.rollout.n, 5)
            self.assertEqual(c.actor_rollout_ref.rollout.multi_turn.max_user_turns, 5)
            actor = c.actor_rollout_ref.actor
            self.assertTrue(actor.use_kl_loss)
            self.assertEqual(actor.kl_loss_coef, 0.001)
            self.assertEqual(actor.optim.lr, 1e-6)
            self.assertEqual(actor.optim.lr_warmup_steps, 10)
            self.assertEqual(actor.policy_loss.loss_mode, "vanilla")
            self.assertEqual(
                Path(c.data.train_files),
                Path(__file__).resolve().parents[1] / "data/train.jsonl",
            )
            self.assertEqual(
                Path(c.data.val_files),
                Path(__file__).resolve().parents[1] / "data/validation.jsonl",
            )

    def test_evaluation(self):
        c = self.config(action="evaluate", model="9b")
        self.assertTrue(c.trainer.val_only and c.trainer.val_before_train)
        self.assertFalse(c.algorithm.rubric.enabled)
        self.assertEqual(
            Path(c.data.val_files),
            Path(__file__).resolve().parents[1] / "data/test.jsonl",
        )
        self.assertFalse(c.actor_rollout_ref.rollout.val_kwargs.do_sample)

    def test_example(self):
        c = self.config(action="inference")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.jsonl"
            path.write_text(
                json.dumps(dict(id="x", question="Example?", golden_answers=[]))
            )
            data = NativeHybridDataset(str(path), None, c.data, is_train=False)
            self.assertEqual(len(data), 1)
            self.assertTrue(data[0]["extra_info"]["is_validation"])

    def test_masks_and_ablation(self):
        rows = [{"valid": True, "base_score": 0.4} for _ in range(3)]
        grades = [
            {"a": {"status": "pass"}, "b": {"status": status}}
            for status in ("pass", "uncertain")
        ] + [None]
        scored = combine_group_rewards(rows, grades)
        self.assertEqual([r["bonus"] for r in scored], [0.1, 0.1, 0])
        self.assertEqual([r["ignored"] for r in scored], [False, False, True])
        self.assertEqual(combine_group_rewards(rows, grades, omit="a")[0]["bonus"], 0)
        self.assertTrue(
            all(
                r["ignored"]
                for r in combine_group_rewards(rows, grades[:1] + [None, None])
            )
        )

    def test_outcome(self):
        info = {
            "answer_only_prediction": "Paris",
            "tool_counts": {"shell": 1, "dense_search": 2},
        }

        def reward():
            return hisearch_reward(
                "nq", "", {"golden_answers": ["Paris"]}, info, call_penalty=0.02
            )["score"]

        self.assertAlmostEqual(reward(), 0.94)
        info["is_validation"] = True
        self.assertEqual(reward(), 1)
        info.update(is_validation=False, invalid_tool_request=True)
        self.assertEqual(reward(), -1)

    def test_routing(self):
        history = [{1, 2, 3}, {1, 2, 4}]
        self.assertEqual(choose("repeat-2", history, "x"), "shell")
        self.assertEqual(choose("repeat-3", history, "x"), "dense_search")
        self.assertEqual(choose("repeat-3", history + [{1, 2, 3}], "x"), "shell")
        self.assertEqual(choose("fixed-step", history, "x"), "shell")
        self.assertEqual(choose("alternating", history, "x"), "dense_search")
        self.assertEqual(
            choose("random", history, "x", seed=29),
            choose("random", history, "x", seed=29),
        )
