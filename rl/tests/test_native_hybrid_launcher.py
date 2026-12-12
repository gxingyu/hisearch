from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from rl.tests import test_hybrid_launcher


class NativeHybridLauncherTests(test_hybrid_launcher.HybridLauncherTests):
    def setUp(self):
        super().setUp()
        repository = Path(__file__).resolve().parents[2]
        for filename in (
            'run_gspo_hybrid_4b_8gpu.sh',
            'run_gspo_hybrid_4b_nosft_8gpu_tool_limit_invalid.sh',
            'run_gspo_hybrid_4b_native_nosft_8gpu_tool_limit_invalid.sh',
            'run_gspo_hybrid_4b_native_optimized.sh',
        ):
            shutil.copyfile(repository / filename, self.root / filename)
        model = self.root / 'models/Qwen3.5-4B'
        model.mkdir()
        (model / 'config.json').write_text('{}')
        self._executable(self.root / '.venv/bin/pgrep', '#!/usr/bin/bash\nexit 1\n')

    def test_optimized_defaults_and_explicit_training_override(self):
        self.ready.touch()
        for label, overrides, val_only, size in (
            ('default', [], 'true', '256'),
            ('training', ['trainer.val_only=false', 'data.val_batch_size=128'], 'false', '128'),
        ):
            result = self.run_script('run_gspo_hybrid_4b_native_optimized.sh', label, *overrides)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = dict(line.lstrip('+').split('=', 1) for line in self.capture.read_text().splitlines())
            self.assertEqual(args['trainer.val_only'], val_only)
            self.assertEqual(args['data.val_batch_size'], size)
            self.assertEqual(args['actor_rollout_ref.rollout.agent.default_agent_loop'],
                             'grepseek_hybrid_native_optimized_agent')
            path = Path(args['actor_rollout_ref.rollout.agent.agent_loop_config_path'])
            self.assertEqual(path.name, 'agent_loops_hybrid_native_optimized.yaml')
            config = Path(__file__).resolve().parents[1] / 'grepseek/trainer/config' / path.name
            profile, = yaml.safe_load(config.read_text())
            self.assertEqual(profile['name'], args['actor_rollout_ref.rollout.agent.default_agent_loop'])
            self.assertEqual(profile['tool_limit_behavior'], 'force_answer')
            self.assertEqual(profile['max_turn_tokens'], 512)
            self.assertEqual(profile['final_answer_max_tokens'], 256)
            for key in ('force_final_answer_at_tool_limit', 'prefill_final_answer_at_tool_limit',
                        'short_final_answer', 'first_valid_tool_call', 'answer_only_reward', 'batch_corpus_search'):
                self.assertIs(profile[key], True)
            self.assertEqual(args['actor_rollout_ref.rollout.multi_turn.format'], 'qwen3_coder')

    def test_native_launcher_trains_raw_4b_with_the_reference_recipe(self):
        self.ready.touch()
        result = self.run_script('run_gspo_hybrid_4b_native_nosft_8gpu_tool_limit_invalid.sh', 'native-training')
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = dict(a.lstrip('+').split('=', 1) for a in self.capture.read_text().splitlines())
        environment = dict(line.split('=', 1) for line in self.environment_capture.read_text().splitlines())
        self.assertEqual(environment['GREPSEEK_MODEL_PATH'], str(self.root / 'models/Qwen3.5-4B'))
        self.assertEqual(arguments['trainer.val_only'], 'false')
        self.assertEqual(arguments['trainer.val_before_train'], 'true')
        self.assertEqual(arguments['trainer.resume_mode'], 'disable')
        self.assertEqual(arguments['trainer.total_training_steps'], '200')
        self.assertEqual(arguments['trainer.save_freq'], '40')
        self.assertEqual(arguments['trainer.test_freq'], '40')
        self.assertEqual(arguments['data.custom_cls.name'], 'NativeHybridDataset')
        self.assertEqual(arguments['actor_rollout_ref.rollout.multi_turn.format'], 'qwen3_coder')
        self.assertEqual(arguments['actor_rollout_ref.actor.policy_loss.loss_mode'], 'gspo')
        self.assertEqual(arguments['actor_rollout_ref.actor.clip_ratio_low'], '0.20')
        self.assertEqual(arguments['actor_rollout_ref.actor.clip_ratio_high'], '0.28')
        self.assertEqual(arguments['algorithm.filter_groups.enable'], 'true')
        self.assertEqual(arguments['custom_reward_function.reward_kwargs.format_penalty'], '1.0')
        self.assertNotIn('wandb.enable=false', self.capture.read_text())
        self.assertFalse(self.started.exists())
