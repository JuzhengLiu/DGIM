import copy
from pathlib import Path
import unittest
from unittest.mock import Mock

from src.config.paths import load_paths
from tools.run_v22 import FullQueue, load_settings, manifest, spec, stage_config
from tools.verify_v22 import validate_result


class FullQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings(load_paths())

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
                    self.assertEqual(cfg["TRAINER"]["OPTIMIZER"], "cadamw")
                    self.assertEqual(cfg["TEACHER"]["ENABLED"], name != "a4_off" and stage == "pretrain")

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
