from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from src.config.paths import load_paths
from tools.run_v22 import load_settings
from tools.run_v26 import prepare_protocol
from tools.run_v30 import FineStudyQueue, REPO, build_stage_config, parent_checkpoint
from tools.teacher_sweep import read_yaml, write_yaml


class FineStudyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = load_settings(load_paths(), REPO / "configs/v30_full.yml")
        self.parents = {e: self.root / f"epoch={e:03d}-step={1807 * e:07d}.ckpt" for e in (20, 25)}
        for path in self.parents.values():
            path.touch()

    def queue(self, gpu):
        queue = FineStudyQueue.__new__(FineStudyQueue)
        queue.root = self.root / f"gpu{gpu}"
        queue.root.mkdir()
        queue.gpu, queue.settings = gpu, self.settings
        queue.paths = {"v30_lsnet_pretrain_dir": str(self.root),
                       "checkpoint_dir": str(self.root / "weights"), "ablation_test_zip": "test.zip"}
        queue.state = {"completed": {}, "failures": {}}
        queue.log = Mock()
        return queue

    def test_full_budget_modes_and_pairing(self):
        self.assertEqual(self.settings["full"], {"finetune": 8})
        self.assertEqual(self.settings["gpu0"], [["L2", "L4"], ["L6", "L5"]])
        self.assertEqual(self.settings["gpu1"], [["L1", "L8"], ["L3", "L7"]])
        for name in self.settings["arms"]:
            cfg = build_stage_config(self.settings, name, "finetune", 8)
            study, trainer = cfg["DGIM"]["FINE_STUDY"], cfg["TRAINER"]
            self.assertEqual(study["MODE"], name)
            self.assertEqual(study["TEACHER_SCHEDULE"], [.5, 1., 1., 1., 1., .5, 0., 0.])
            self.assertEqual(cfg["DGIM"]["BACKBONE_TYPE"], "LSNet")
            self.assertFalse(cfg["DGIM"]["FINE"]["NO_GRAD_MATCH"])
            self.assertFalse(cfg["TEACHER"]["ENABLED"])
            self.assertTrue(cfg["DATASET"]["PAIRED_AUGMENTATION"])
            self.assertTrue(cfg["DATASET"]["PAIRED_WINDOW_SAMPLING"])
            self.assertEqual((trainer["EXP_NAME"], trainer["BATCH_SIZE"], trainer["OPTIMIZER"],
                              trainer["MAX_EPOCHS"], trainer["SEED"], trainer["CUDA_MEMORY_FRACTION"]),
                             (name, 4, "adamw", 8, 66, .45))
            self.assertEqual(trainer["SAVE_EVERY_N_EPOCHS"], 1)
            self.assertFalse(trainer["EARLY_STOP_ENABLED"])

    def test_parallel_pairs_and_independent_retry(self):
        for gpu in (0, 1):
            queue = self.queue(gpu)
            groups = self.settings[queue.root.name]
            events = []
            barrier = Barrier(2)

            def stage(arm, tier, stage, parent):
                name = arm["name"]
                events.append(name)
                self.assertEqual((tier, stage), ("full", "finetune"))
                self.assertEqual(parent, self.parents[20 if name == "L1" else 25])
                barrier.wait(timeout=5)
                if name == groups[0][0]:
                    raise RuntimeError("interrupted scoring")
                return Path(name, "F8.ckpt")

            queue.stage = stage
            with self.assertRaisesRegex(RuntimeError, "Retry incomplete arms"):
                queue.run_stages()
            self.assertCountEqual(events[:2], groups[0])
            self.assertCountEqual(events[2:], groups[1])
            self.assertEqual(list(queue.state["failures"]), ["finetune/" + groups[0][0]])
            self.assertEqual(len(queue.state["completed"]), 3)
            queue.stage = Mock(return_value=Path("F8.ckpt"))
            queue.run_stages()
            queue.run_stages()
            queue.stage.assert_called_once()
            self.assertEqual(queue.stage.call_args.args[0]["name"], groups[0][0])
            self.assertEqual(queue.state["status"], "complete")
            self.assertEqual(len(queue.state["completed"]), 4)

    def test_external_parent_then_resume_and_publish_every_epoch(self):
        queue = self.queue(1)
        queue.settings["full"]["finetune"] = 2
        queue.env, queue.test_hash = {}, "zip"
        events = []
        directory = Path(queue.paths["checkpoint_dir"]) / "L1/finetune/gpu1"
        directory.mkdir(parents=True)

        def train(args, cwd, env, stream, gpu, limit):
            epoch = int(args[args.index("--stop-after-epoch")+1])
            events.append(("train", epoch))
            self.assertEqual(gpu, 1)
            self.assertIsNone(limit)
            if epoch == 1:
                self.assertEqual(args[-3:], ["--fresh", "--pretrained", str(self.parents[20])])
            else:
                self.assertEqual(args[-2:], ["--resume", str(directory / "epoch=001-step=1.ckpt")])
            (directory / f"epoch={epoch:03d}-step={epoch}.ckpt").touch()
            return 23.

        def score(ckpt, archive, output, digest, gpu, diagnostics, board_limit_gb):
            epoch = int(ckpt.name[6:9])
            events.append(("score", epoch))
            self.assertEqual((gpu, diagnostics), (1, True))
            return dict(arm="L1", stage="finetune", epoch=epoch, run="gpu1", batch=4,
                        physical_gpu=gpu, checkpoint=str(ckpt), checkpoint_mtime_ns=ckpt.stat().st_mtime_ns,
                        zip_sha256=digest, optimizer="adamw", teacher={"ENABLED": False},
                        groups={"ALL/ALL": [890, .87, 2100, 875, 875/890, 2.44]},
                        metrics={"pre": .87, "ncm": 2100})

        with patch("tools.board_budget.run_limited", side_effect=train), \
                patch("tools.paired_experiments.score_one", side_effect=score), \
                patch("tools.paired_experiments.epoch_losses", return_value={"loss": .5}):
            queue.finetune("L1")
            queue.finetune("L1")
        self.assertEqual(events, [("train", 1), ("score", 1), ("train", 2), ("score", 2)])
        self.assertTrue((queue.root / "epoch_metrics.xlsx").is_file())
        self.assertEqual(len(list((queue.root / "L1/metrics").glob("*.json"))), 2)

    def test_short_protocol_keeps_paired_subset_and_rejects_ambiguous_parent(self):
        study = read_yaml(REPO / "configs/v30_full.yml")
        study["full"]["finetune"] = 1
        short = self.root / "short.yml"
        write_yaml(short, study)
        paths = load_paths()
        with patch("tools.run_v26.training_targets", return_value=[str(i) for i in range(100)]), \
                patch("tools.run_v26.archive_digest", return_value="test"):
            first = prepare_protocol(self.root, paths, short, verify_pairs=80)
            self.assertEqual(first[0]["full"], {"finetune": 1})
            self.assertEqual(first[1]["selected"], 80)
            self.assertEqual(first, prepare_protocol(self.root, paths))
        (self.root / "epoch=025-step=2.ckpt").touch()
        with self.assertRaisesRegex(ValueError, "found 2"):
            parent_checkpoint(self.root, 25)


if __name__ == "__main__":
    unittest.main()
