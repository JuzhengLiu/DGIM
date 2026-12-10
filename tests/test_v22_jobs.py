import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock, patch

from src.config.paths import load_paths
from tools.board_budget import run_limited
from tools.run_v22 import FullQueue, freeze_training_paths, load_settings, manifest, spec, stage_config
from tools.teacher_sweep import write_yaml
from tools.verify_v22 import validate_result


class FullQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings(load_paths())

    def test_resume_uses_the_historical_optimizer_snapshot(self):
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / "experiments.yml"
            historical = copy.deepcopy(self.settings)
            historical["trainer"].update(OPTIMIZER="cadamw", CADAMW_DECAY=0.01)
            write_yaml(snapshot, {"gpu": 1, **historical})
            self.assertEqual(load_settings(load_paths(), snapshot=snapshot), historical)

    def test_resume_preserves_historical_paths_before_vit_extractor(self):
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / 'paths.yml'
            current = load_paths()
            old = {k: v for k, v in current.items() if k not in ('vith_source_dir', 'vith_checkpoint')}
            write_yaml(snapshot, {'paths': old})
            before = snapshot.read_bytes()
            freeze_training_paths(snapshot, current)
            self.assertEqual(snapshot.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, 'Run identity changed'):
                freeze_training_paths(snapshot, {**current, 'teacher_cache_dir': 'different-cache'})

    def test_full_data_training_with_matched_schedules(self):
        expected = [["a4_off", "a4_rank"], ["repvgg_rank", "lsnet_rank"]]
        self.assertEqual(self.settings["full"], {"pretrain": 25, "finetune": 25})
        for gpu, order in enumerate(expected):
            setup = self.settings[f"gpu{gpu}"]
            self.assertEqual(setup["order"], order)
            for name in order:
                arm = spec(self.settings, name, setup["batch"])
                for stage in self.settings["full"]:
                    cfg = stage_config(self.settings, arm, "case", stage, 25)
                    self.assertEqual(cfg["TRAINER"]["SEED"], cfg["DGIM"]["SHARED_HEAD_SEED"])
                    self.assertTrue(cfg["DATASET"]["PAIRED_AUGMENTATION"])
                    self.assertTrue(cfg["TRAINER"]["CHECKPOINT_COARSE"])
                    self.assertEqual(cfg["TRAINER"]["SAVE_EVERY_N_EPOCHS"], 1)
                    self.assertEqual(cfg["TRAINER"]["OPTIMIZER"], "adamw")
                    self.assertEqual(cfg["TRAINER"]["ADAMW_DECAY"], 0.1)
                    self.assertEqual(cfg["TEACHER"]["ENABLED"], name != "a4_off" and stage == "pretrain")

    def test_training_monitor_allows_a_high_start_and_high_sample_without_a_limit(self):
        train, monitor = MagicMock(), MagicMock()
        train.__enter__.return_value = train
        monitor.__enter__.return_value = monitor
        train.poll.return_value = train.wait.return_value = 0
        monitor.stdout = ["31000\n"]
        with patch("tools.board_budget.subprocess.check_output", return_value="30500"), \
                patch("tools.board_budget.subprocess.Popen", side_effect=[train, monitor]):
            peak = run_limited(["train"], ".", {}, None, 1, None)
        self.assertEqual(peak, 31000 * 2**20 / 1e9)
        train.kill.assert_not_called()

    def test_full_queue_trains_and_scores_past_board_target(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            queue = FullQueue.__new__(FullQueue)
            queue.root, queue.gpu, queue.settings = root, 1, {**self.settings, "full": {"pretrain": 1}}
            queue.paths = {"checkpoint_dir": str(root/"weights"), "ablation_test_zip": "archive"}
            queue.env, queue.test_hash, queue.log = {}, "hash", Mock()
            arm = spec(self.settings, "repvgg_rank", 10)
            checkpoint = root/"weights"/"repvgg_rank"/"pretrain"/root.name/"epoch=001-step=0000001.ckpt"
            def train(cmd, cwd, env, stream, gpu, limit):
                self.assertNotIn("--board-limit-gb", cmd)
                self.assertNotIn("--gpu-headroom-gb", cmd)
                self.assertIsNone(limit)
                checkpoint.parent.mkdir(parents=True)
                checkpoint.touch()
                return 32.0
            measured = {"metrics": {"pairs": 890, "pre": 0.0, "ncm": 0.0}}
            with patch("tools.board_budget.run_limited", side_effect=train), \
                    patch("tools.paired_experiments.score_one", return_value=measured) as score, \
                    patch("tools.paired_experiments.epoch_losses", return_value={}), \
                    patch("tools.paired_experiments.publish_epoch_workbook"):
                self.assertEqual(queue.stage(arm, "full", "pretrain"), checkpoint)
            self.assertIsNone(score.call_args.kwargs["board_limit_gb"])
            self.assertEqual(measured["training_peak_GB"], 32.0)

    def test_resume_does_not_advance_to_second_arm_until_first_finishes(self):
        queue = FullQueue.__new__(FullQueue)
        queue.settings = self.settings
        queue.state = {"completed": {}, "failures": {}}
        queue.save, queue.log = Mock(), Mock()
        queue.stage = Mock(side_effect=[Path("P25"), RuntimeError("score")])
        with self.assertRaises(RuntimeError):
            queue.run_full(["a4_off", "a4_rank"], 13)
        self.assertEqual(queue.state["active"], "a4_off")
        self.assertFalse(queue.state["completed"])
        queue.stage = Mock(side_effect=[Path("P25"), Path("F25"), Path("P25b"), Path("F25b")])
        queue.run_full(["a4_off", "a4_rank"], 13)
        self.assertEqual(queue.stage.call_args_list[1].args[-1], Path("P25"))
        self.assertEqual(queue.stage.call_args_list[3].args[-1], Path("P25b"))
        self.assertEqual(queue.state["status"], "complete")
        self.assertFalse(queue.state["failures"])

    def test_repeatability_is_checked_at_every_epoch(self):
        epochs = [{"stage": stage, "epoch": epoch, "matcher_sha256": "a", "losses": {"loss": 1.0}}
                  for stage, epoch in (("pretrain", 1), ("pretrain", 2), ("finetune", 1))]
        reference = dict(epochs=epochs, seed=66, batch=2, steps=2, gpu=0, arm="a4_rank",
                         selection_sha256=manifest(["scene/a", "scene/b"])["selection_sha256"])
        result = copy.deepcopy(reference)
        result.update(training_peaks=[31.0], continuous=True)
        validate_result(result, reference, False)
        cross = {**result, "gpu": 1, "numeric_runtime": {"device": "same"}}
        validate_result(cross, {**reference, "numeric_runtime": {"device": "same"}}, False, cross_gpu=True)
        with self.assertRaisesRegex(ValueError, "numeric_runtime"):
            validate_result(cross, {**reference, "numeric_runtime": {"device": "other"}}, False, cross_gpu=True)
        result["epochs"][1]["losses"]["loss"] = 0.9
        with self.assertRaisesRegex(ValueError, "losses"):
            validate_result(result, reference, False)
        result["seed"] = 67
        with self.assertRaisesRegex(ValueError, "parameters"):
            validate_result(result, reference, True)
        result["epochs"][0]["matcher_sha256"] = "b"
        validate_result(result, reference, True)
        result["epochs"].pop()
        with self.assertRaisesRegex(ValueError, "complete"):
            validate_result(result, reference, True)


if __name__ == "__main__":
    unittest.main()
