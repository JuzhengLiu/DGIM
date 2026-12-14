from pathlib import Path
from threading import Barrier
import unittest
from unittest.mock import Mock

from src.config.paths import load_paths
from tools.run_v22 import load_settings
from tools.run_v28 import GroupedQueue, REPO, build_stage_config


class GroupedQueueTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(load_paths(), REPO / "configs/v28_full.yml")

    def queue(self, gpu):
        queue = GroupedQueue.__new__(GroupedQueue)
        queue.gpu, queue.settings = gpu, self.settings
        queue.state = {"completed": {}, "failures": {}}
        queue.save, queue.log = Mock(), Mock()
        return queue

    def test_six_arms_have_the_expected_training_and_gradient_settings(self):
        expected = {
            "repvgg_b4": ("RepVGG", 4, False),
            "repvgg_b4_nograd": ("RepVGG", 4, True),
            "lsnet_b4": ("LSNet", 4, False),
            "lsnet_b4_nograd": ("LSNet", 4, True),
            "lsnet_aa_b8": ("LSNetAntiAlias", 8, False),
            "lsnet_gate_b8": ("LSNetCrossScale", 8, False),
        }
        self.assertEqual(self.settings["full"], {"pretrain": 25, "finetune": 25})
        self.assertEqual(set(self.settings["arms"]), set(expected))
        for name, (backbone, batch, no_grad) in expected.items():
            for stage in self.settings["full"]:
                config = build_stage_config(self.settings, name, stage, 25)
                trainer = config["TRAINER"]
                self.assertEqual(trainer["RUN_NAME"], "gpu0" if batch == 4 else "gpu1")
                self.assertEqual(trainer["EXP_NAME"], name)
                self.assertEqual((trainer["OPTIMIZER"], trainer["BATCH_SIZE"], trainer["SEED"]),
                                 ("adamw", batch, 66))
                self.assertEqual((trainer["MAX_EPOCHS"], trainer["SAVE_EVERY_N_EPOCHS"]), (25, 1))
                self.assertEqual(trainer.get("CUDA_MEMORY_FRACTION", 1.), .45 if batch == 4 else 1.)
                self.assertFalse(trainer["EARLY_STOP_ENABLED"])
                self.assertEqual(config["DGIM"]["BACKBONE_TYPE"], backbone)
                self.assertIs(config["DGIM"]["FINE"]["NO_GRAD_MATCH"], no_grad)
                self.assertFalse(config["TEACHER"]["ENABLED"])
                self.assertTrue(config["DATASET"]["PAIRED_AUGMENTATION"])
                self.assertTrue(config["DATASET"]["PAIRED_WINDOW_SAMPLING"])

    def test_parallel_group_barriers_serial_groups_and_own_finetune_parent(self):
        for gpu in (0, 1):
            queue = self.queue(gpu)
            groups = self.settings[f"gpu{gpu}"]
            # A one-worker implementation will time out on a two-member group.
            ready = {(stage, name): barrier for stage in ("pretrain", "finetune")
                     for group in groups for barrier in [Barrier(len(group))] for name in group}
            events = []

            def stage_worker(arm, tier, stage, parent):
                name = arm["name"]
                self.assertEqual(tier, "full")
                self.assertEqual(parent, Path(name, "pretrain", "25.ckpt") if stage == "finetune" else None)
                events.append((stage, name))
                ready[stage, name].wait(timeout=5)
                return Path(name, stage, "25.ckpt")

            queue.stage = stage_worker
            queue.run_stages()
            queue.run_stages()
            for stage in ("pretrain", "finetune"):
                for group in groups:
                    self.assertCountEqual(events[:len(group)], [(stage, name) for name in group])
                    del events[:len(group)]
            self.assertEqual(events, [])
            self.assertEqual(queue.state["status"], "complete")

    def test_failed_peer_does_not_discard_finished_arms_or_start_the_next_group(self):
        queue = self.queue(0)
        tasks = []

        def stage_worker(arm, tier, stage, parent):
            name = arm["name"]
            tasks.append((stage, name))
            if name == "repvgg_b4_nograd" and stage == "pretrain":
                raise RuntimeError("interrupted evaluation")
            return Path(name, stage, "25.ckpt")

        queue.stage = stage_worker
        with self.assertRaisesRegex(RuntimeError, "interrupted evaluation"):
            queue.run_stages()
        self.assertEqual(queue.state["status"], "interrupted")
        self.assertEqual(set(queue.state["completed"]), {"pretrain/repvgg_b4"})
        self.assertEqual(set(queue.state["failures"]), {"pretrain/repvgg_b4_nograd"})
        self.assertEqual(len(tasks), 2)
        queue.stage = Mock(return_value=Path("25.ckpt"))
        queue.run_stages()
        self.assertEqual(queue.stage.call_count, 7)
        self.assertEqual(queue.stage.call_args_list[0].args[0]["name"], "repvgg_b4_nograd")
        self.assertFalse(queue.state["failures"])


if __name__ == "__main__":
    unittest.main()
