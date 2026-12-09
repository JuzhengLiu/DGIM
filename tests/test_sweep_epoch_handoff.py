"""The sweep must publish each epoch before it advances and resume the original trajectory."""

import importlib.util
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from tools import teacher_sweep


class SweepEpochTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "sweep"
        self.root.mkdir()
        self.sweep = teacher_sweep.Sweep.__new__(teacher_sweep.Sweep)
        self.sweep.root = self.root
        self.sweep.paths = {"checkpoint_dir": self.root.parent / "weights"}
        self.sweep.config = {
            "gpu_headroom_gb": 3, "screen": {"pretrain": 2, "finetune": 2},
            "deep": {"pretrain": 3, "finetune": 2}, "base_trainer": {},
            "trainer": {"BATCH_SIZE": 8}, "pretrain": {}, "finetune": {},
        }
        self.sweep.state = {"timings": {}}
        self.teacher = {"ENABLED": True}
        self.events = []
        self.sweep.execute = self.train
        self.sweep.score = self.score
        self.sweep.log = lambda _: None
        self.workbook = self.enter_patch("publish_epoch_workbook", self.publish)
        self.enter_patch("report")

    def enter_patch(self, name, side_effect=None):
        patcher = patch.object(teacher_sweep, name, side_effect=side_effect)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def train(self, cmd, log, reserve):
        config = teacher_sweep.read_yaml(cmd[cmd.index("--config") + 1])
        trainer = config["TRAINER"]
        stage, arm = trainer["STAGE"], trainer["EXP_NAME"]
        epoch = int(cmd[cmd.index("--stop-after-epoch") + 1])
        self.events.append(("train", arm, stage, epoch))
        self.assertEqual(trainer["BATCH_SIZE"], 8)
        self.assertEqual(trainer["SAVE_EVERY_N_EPOCHS"], 1)
        self.assertEqual(config["TEACHER"]["ENABLED"], stage == "pretrain")
        self.assertEqual(trainer["MAX_EPOCHS"], 3 if log.parent.name == "aux_s66" and
                         Path(cmd[cmd.index("--config") + 1]).stem == "deep_pretrain" else 2)
        ckpts = self.sweep.paths["checkpoint_dir"] / arm / stage / self.root.name
        ckpts.mkdir(parents=True, exist_ok=True)
        if epoch == 1:
            self.assertIn("--fresh", cmd)
            if stage == "finetune":
                expected = 3 if arm.endswith("_deep") else 2
                previous = Path(cmd[cmd.index("--pretrained") + 1])
                self.assertTrue(previous.is_file())
                self.assertEqual(previous.name, f"epoch={expected:03d}-step={expected:07d}.ckpt")
        else:
            previous = ckpts / f"epoch={epoch-1:03d}-step={epoch-1:07d}.ckpt"
            self.assertIn("--resume", cmd)
            self.assertEqual(cmd[cmd.index("--resume") + 1], previous)
            self.assertNotIn("--pretrained", cmd)
        (ckpts / f"epoch={epoch:03d}-step={epoch:07d}.ckpt").touch()
        return 1

    def score(self, arm, stage, ckpt, epoch):
        self.assertTrue(ckpt.is_file())
        self.events.append(("score", arm.name, stage, epoch))
        metrics = arm / "metrics"
        metrics.mkdir(exist_ok=True)
        (metrics / f"{stage}-e{epoch:03d}.json").write_text("{}")
        return {"pairs": 890}

    def publish(self, root, required):
        self.assertTrue(required.is_file())
        stage, epoch = required.stem.split("-e")
        self.events.append(("publish", required.parent.parent.name, stage, int(epoch)))

    def stage(self, tier, stage, init=None):
        return self.sweep.stage("aux", 66, tier, stage, self.teacher, init)[0]

    def test_each_new_epoch_scores_and_publishes_before_the_next_train(self):
        screen_ckpt = self.stage("screen", "pretrain")
        self.stage("screen", "finetune", screen_ckpt)
        deep_ckpt = self.stage("deep", "pretrain")
        self.stage("deep", "finetune", deep_ckpt)
        trained = [(arm, stage, epoch) for event, arm, stage, epoch in self.events if event == "train"]
        self.assertEqual(trained, [
            ("aux_s66", "pretrain", 1), ("aux_s66", "pretrain", 2),
            ("aux_s66", "finetune", 1), ("aux_s66", "finetune", 2),
            ("aux_s66", "pretrain", 3), ("aux_s66_deep", "finetune", 1),
            ("aux_s66_deep", "finetune", 2)])
        for index, (event, *key) in enumerate(self.events):
            if event == "train":
                self.assertEqual(self.events[index + 1:index + 3],
                                 [("score", *key), ("publish", *key)])

    def test_excel_failure_stops_arm_and_resume_uses_archived_epoch(self):
        self.workbook.side_effect = OSError("write failed")
        with self.assertRaisesRegex(ValueError, "Missing published"):
            self.stage("screen", "pretrain")
        self.assertEqual(self.workbook.call_count, 2)
        self.workbook.side_effect = self.publish
        self.stage("screen", "pretrain")
        self.assertEqual([epoch for event, _, _, epoch in self.events if event == "train"], [1, 2])
        self.assertFalse(self.sweep.state["unscored"])


@unittest.skipUnless(importlib.util.find_spec("pytorch_lightning"), "requires the training environment")
class LightningResumeTests(unittest.TestCase):
    def test_split_matches_continuous_optimizer_scheduler_parameters_and_rng(self):
        import numpy as np
        import pytorch_lightning as pl
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from src.lightning.checkpoint import StageCheckpoint, StopAfterEpoch

        class Tiny(pl.LightningModule):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([0.1]))

            def training_step(self, batch, batch_idx):
                target = batch[0] + random.random() + np.random.random() + torch.rand(())
                return (self.weight - target).square().mean()

            def configure_optimizers(self):
                optimizer = torch.optim.Adam(self.parameters(), lr=0.01)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
                return [optimizer], [scheduler]

        def fit(where, stop, resume=None):
            pl.seed_everything(7)
            trainer = pl.Trainer(
                max_epochs=2, accelerator="cpu", devices=1, logger=False, enable_progress_bar=False,
                num_sanity_val_steps=0, enable_model_summary=False,
                callbacks=[StopAfterEpoch(stop), StageCheckpoint(where, 1, False)],
            )
            data = TensorDataset(torch.arange(6.0))
            loader = DataLoader(data, batch_size=2, generator=torch.Generator().manual_seed(44))
            trainer.fit(Tiny(), train_dataloaders=loader, ckpt_path=str(resume) if resume else None)
            last = max(where.glob("epoch=*.ckpt"))
            return last, torch.load(last, map_location="cpu", weights_only=False)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, whole = fit(root / "whole", None)
            first, _ = fit(root / "split", 1)
            _, split = fit(root / "split", None, first)
            self.assertEqual(split["global_step"], whole["global_step"])
            self.assertEqual(split["global_step"], 6)
            self.assertEqual(split["lr_schedulers"], whole["lr_schedulers"])
            self.assertTrue(torch.equal(split["state_dict"]["weight"], whole["state_dict"]["weight"]))
            split_opt = split["optimizer_states"][0]
            whole_opt = whole["optimizer_states"][0]
            self.assertEqual(split_opt["param_groups"], whole_opt["param_groups"])
            for key, value in whole_opt["state"][0].items():
                self.assertTrue(torch.equal(split_opt["state"][0][key], value), key)


if __name__ == "__main__":
    unittest.main()
