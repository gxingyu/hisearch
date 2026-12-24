# Modified for HiSearch. See NOTICE.
"""QA datasets shared by the training and evaluation entry points."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class NativeHybridDataset(Dataset):
    """Read benchmark rows. The policy's chat template supplies the native tool definitions."""

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer,
        config,
        processor=None,
        max_samples: int = -1,
        is_train: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.config = config
        self.is_train = is_train

        # Resolve data file path
        if isinstance(data_files, list):
            data_path = data_files[0]
        else:
            data_path = data_files

        # Generic JSONL loader — accepts any record with id/qid + question/query +
        # golden_answers (FlashRAG-style). Works for NQ, HotpotQA, MuSiQue, etc.
        # without modification; the paper's RL uses NQ + HotpotQA.
        from hisearch.data.qa import load_qa_examples

        raw_examples = load_qa_examples(data_path)

        # Filter unanswerable examples
        answerable_only = bool(config.get("answerable_only", True))
        if answerable_only:
            before = len(raw_examples)
            raw_examples = [ex for ex in raw_examples if ex.golden_answers]
            logger.info(
                f"answerable_only filter: {before} → {len(raw_examples)} examples"
            )

        # Debug-mode subsetting
        debug_mode_key = "debug_mode_train" if is_train else "debug_mode_val"
        debug_num_key = (
            "debug_num_samples_train" if is_train else "debug_num_samples_val"
        )
        debug_mode = bool(config.get(debug_mode_key, False))
        if debug_mode:
            debug_num = int(
                config.get(debug_num_key, config.get("debug_num_samples", 32))
            )
            raw_examples = raw_examples[:debug_num]
            logger.info(f"debug_mode: using {len(raw_examples)} examples")

        self.examples = raw_examples
        logger.info(
            f"HiSearchDataset ({'train' if is_train else 'val'}): {len(self.examples)} examples from {data_path}"
        )

        # Build system prompt (done once; same for all examples)
        self._system_prompt = self._build_system_prompt(config)

    def _build_system_prompt(self, config):
        return Path(config["system_prompt_path"]).read_text(encoding="utf-8").strip()

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from hisearch.prompting import build_initial_messages

        example = self.examples[idx]

        raw_prompt = build_initial_messages(
            query=example.query,
            system_prompt=self._system_prompt,
            retrieval_instruction="",
        )

        return {
            "raw_prompt": raw_prompt,
            # VERL groups validation metrics by data_source. Preserve the
            # benchmark name for the mixed FlashRAG validation file; retain
            # the qid for legacy files that do not carry a source field.
            "data_source": example.source or example.qid,
            "extra_info": {
                "qid": example.qid,
                "question": example.query,
                "golden_answers": example.golden_answers,
                "sample_index": idx,
                "is_validation": not self.is_train,
            },
            "reward_model": {
                "ground_truth": {
                    "qid": example.qid,
                    "golden_answers": example.golden_answers,
                }
            },
            "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
            "index": idx,
        }
