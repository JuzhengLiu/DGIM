from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.config.paths import load_paths
from tools.run_v22 import load_settings
from tools.run_v29 import REPO, SynchronizedQueue, build_stage_config
from tools.teacher_sweep import read_yaml, write_yaml


class TwoCardQueueTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_settings(load_paths(), REPO / "configs/v29_full.yml")
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for gpu in (0, 1):
            (self.root / f"gpu{gpu}").mkdir()

    def queue(self, gpu):
        queue = SynchronizedQueue.__new__(SynchronizedQueue)
        queue.root = self.root / f"gpu{gpu}"
        queue.gpu, queue.settings = gpu, self.settings
        queue.state = {"completed": {}, "failures": {}}
        queue.log = Mock()
        return queue

    def test_six_arms_retain_batch_gradient_and_memory_settings_on_their_assigned_card(self):
        arms = self.settings["arms"]
        self.assertEqual(self.settings["full"], {"pretrain": 25, "finetune": 25})
        self.assertEqual(arms["lsnet_combo_b8"]["backbone"], "LSNetAAContextGate")
        self.assertEqual(arms["lsnet_aa_b8"]["backbone"], "LSNetAntiAlias")
        scheduled = []
        for gpu in ("gpu0", "gpu1"):
            for group in self.settings[gpu]:
                scheduled.extend(group)
                for name in group:
                    for stage in self.settings["full"]:
                        cfg = build_stage_config(self.settings, name, stage, 25)
                        trainer = cfg["TRAINER"]
                        self.assertEqual(trainer["RUN_NAME"], gpu)
                        self.assertEqual(trainer["BATCH_SIZE"], 4 if "_b4" in name else 8)
                        self.assertEqual(trainer.get("CUDA_MEMORY_FRACTION", 1.), .45 if len(group) > 1 else 1.)
                        self.assertEqual((trainer["SEED"], trainer["OPTIMIZER"]), (66, "adamw"))
                        self.assertEqual(trainer["SAVE_EVERY_N_EPOCHS"], 1)
                        self.assertFalse(cfg["TEACHER"]["ENABLED"])
                        self.assertEqual(cfg["DGIM"]["FINE"]["NO_GRAD_MATCH"], name.endswith("_nograd"))
        self.assertCountEqual(scheduled, ["repvgg_b4", "repvgg_b4_nograd", "lsnet_b4",
                                          "lsnet_b4_nograd", "lsnet_aa_b8", "lsnet_combo_b8"])

    def test_neither_lane_finetunes_before_peer_last_evaluation_and_peer_can_restart(self):
        for gpu in (0, 1):
            with self.subTest(gpu=gpu):
                queue = self.queue(gpu)
                peer = self.queue(1 - gpu)
                local_keys = {f"pretrain/{n}" for group in self.settings[queue.root.name] for n in group}
                peer_keys = [f"pretrain/{n}" for group in self.settings[peer.root.name] for n in group]
                peer.state["completed"] = dict.fromkeys(peer_keys[:-1], "P25.ckpt")
                peer.state["status"] = "interrupted"
                peer.save()
                calls = []

                def stage(arm, tier, stage, parent):
                    name = arm["name"]
                    if stage == "finetune":
                        self.assertEqual(set(peer.state["completed"]), set(peer_keys))
                        self.assertEqual(parent, Path(name) / "pretrain.ckpt")
                    calls.append((name, stage))
                    return Path(name) / f"{stage}.ckpt"

                def peer_recovers(_):
                    state = read_yaml(queue.root / "state.yml")
                    self.assertEqual(state["status"], "waiting_for_pretrains")
                    self.assertEqual(set(state["completed"]), local_keys)
                    self.assertTrue(all(stage == "pretrain" for _, stage in calls))
                    if peer.state["status"] == "interrupted":
                        peer.state.update(status="running", active=[peer_keys[-1]])
                    else:
                        peer.state["completed"][peer_keys[-1]] = "P25.ckpt"
                    peer.save()

                queue.stage = stage
                with patch("tools.run_v29.time.sleep", side_effect=peer_recovers) as wait:
                    queue.run_stages()
                    queue.run_stages()
                self.assertEqual(wait.call_count, 2)
                self.assertEqual(queue.state["status"], "complete")
                self.assertEqual(len(calls), 2 * len(local_keys))

    def test_local_failure_cannot_release_other_lane(self):
        queue = self.queue(1)
        queue.stage = Mock(side_effect=RuntimeError("evaluation failed"))
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            queue.run_stages()
        state = read_yaml(queue.root / "state.yml")
        self.assertEqual(state["status"], "interrupted")
        self.assertFalse(state["completed"])
        self.assertTrue(state["failures"])


if __name__ == "__main__":
    unittest.main()
