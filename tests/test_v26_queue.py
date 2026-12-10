from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.config.paths import load_paths
from tools.run_v22 import load_settings, spec, stage_config
from tools.run_v26 import REPO, StageMajorQueue, prepare_protocol
from tools.teacher_sweep import read_yaml


class StageMajorQueueTests(unittest.TestCase):
    def setUp(self):
        self.config = REPO / "configs/v26_full.yml"
        self.settings = load_settings(load_paths(), self.config)

    def test_all_eight_arms_follow_the_same_budget(self):
        self.assertEqual(self.settings["full"], {"pretrain": 25, "finetune": 25})
        self.assertEqual(self.settings["seed"], 66)
        order = self.settings["gpu0"] + self.settings["gpu1"]
        expected = ["RepVGGOrientation", "RepVGGCrossScale", "RepVGGAntiAlias", "RepVGGContext",
                    "RepVGG", "RepVGG", "LSNet", "LSNet"]
        for name, backbone in zip(order, expected):
            arm = spec(self.settings, name, self.settings["batch"])
            self.assertEqual(arm["backbone"], backbone)
            for stage in ("pretrain", "finetune"):
                cfg = stage_config(self.settings, arm, "gpu", stage, self.settings["full"][stage])
                trainer = cfg["TRAINER"]
                self.assertEqual((trainer["OPTIMIZER"], trainer["BATCH_SIZE"], trainer["MAX_EPOCHS"]),
                                 ("adamw", 8, 25))
                self.assertEqual(trainer["SAVE_EVERY_N_EPOCHS"], 1)
                self.assertFalse(trainer["EARLY_STOP_ENABLED"])
                self.assertTrue(cfg["DATASET"]["PAIRED_AUGMENTATION"])
                self.assertTrue(cfg["DATASET"]["PAIRED_WINDOW_SAMPLING"])
                self.assertEqual(cfg["TEACHER"]["ENABLED"], stage == "pretrain" and name.endswith("_rank"))
        self.assertEqual(len(set(order)), 8)

    def test_resume_finishes_all_pretrains_and_uses_each_arms_own_p25(self):
        queue = StageMajorQueue.__new__(StageMajorQueue)
        queue.gpu, queue.settings = 1, self.settings
        queue.state = {"completed": {}, "failures": {}}
        queue.save, queue.log = Mock(), Mock()
        p25 = {n: Path("ckpts") / n / "pretrain/epoch=025.ckpt" for n in self.settings["gpu1"]}
        queue.stage = Mock(side_effect=[p25["repvgg_off"], RuntimeError("test evaluation interruption")])
        with self.assertRaisesRegex(RuntimeError, "evaluation interruption"):
            queue.run_stages()
        self.assertEqual(queue.state["active"], "pretrain/repvgg_rank")
        self.assertEqual(queue.state["completed"], {"pretrain/repvgg_off": str(p25["repvgg_off"])})
        self.assertEqual(queue.state["status"], "interrupted")
        order = self.settings["gpu1"]
        queue.stage = Mock(side_effect=[p25[n] for n in order[1:]] +
                                       [Path("ckpts") / n / "finetune/epoch=025.ckpt" for n in order])
        queue.run_stages()
        jobs = [(c.args[0]["name"], c.args[2], c.args[3]) for c in queue.stage.call_args_list]
        self.assertEqual(jobs, [(n, "pretrain", None) for n in order[1:]] +
                               [(n, "finetune", p25[n]) for n in order])
        self.assertEqual(queue.state["status"], "complete")
        self.assertEqual(len(queue.state["completed"]), 8)
        queue.stage.reset_mock()
        queue.run_stages()
        queue.stage.assert_not_called()

    def test_both_lanes_and_resumption_share_a_single_frozen_subset(self):
        paths = load_paths()
        with TemporaryDirectory() as directory, \
                patch("tools.run_v26.training_targets", return_value=[f"scene/{i}" for i in range(32)]), \
                patch("tools.run_v26.archive_digest", return_value="fixed"):
            root = Path(directory)
            a = prepare_protocol(root, paths, self.config, verify_pairs=8)
            b = prepare_protocol(root, paths)
            self.assertEqual(a, b)
            self.assertEqual(read_yaml(root / "train.yml"), a[1])
            protocol = read_yaml(root / "protocol.yml")
            self.assertEqual(protocol["train_sha256"], a[1]["selection_sha256"])
            self.assertEqual(protocol["train_pairs"], 8)
            with self.assertRaisesRegex(ValueError, "Run identity changed"):
                prepare_protocol(root, paths, self.config, verify_pairs=16)


if __name__ == "__main__":
    unittest.main()
