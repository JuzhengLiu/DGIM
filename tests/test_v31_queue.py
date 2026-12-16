"""P20 study scheduling, gradient semantics and cross-lane selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock

from openpyxl import load_workbook
import torch

from src.config.default import get_cfg_defaults
from src.config.fine_study import P20_TEACHERS, fine_teacher_strength
from src.config.paths import load_paths
from src.lightning.data import MultiSceneDataModule
from src.losses.window_precision import precision_loss
from tools.run_v22 import load_settings
from tools.run_v30 import REPO
from tools.run_v31 import P20Queue
from tools.study_selection import choose, rank_record


class P20StudyTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = load_settings(load_paths(), REPO / "configs/v31_full.yml")
        self.selection = self.settings["selection"]

    def queue(self, gpu):
        q = P20Queue.__new__(P20Queue)
        q.gpu, q.settings = gpu, self.settings
        q.root = self.root / f"gpu{gpu}"
        q.root.mkdir(exist_ok=True)
        q.paths = {"v30_lsnet_pretrain_dir": str(self.root)}
        q.log = Mock()
        q.state = {"completed": {}, "failures": {}}
        return q

    def test_four_pairs_per_card_share_p20_and_teacher_controls(self):
        expected = [[["M01", "M07"], ["M04", "M09"], ["D13", "M11"], ["D15", "M10"]],
                    [["M02", "M06"], ["M12", "M03"], ["D14", "M08"], ["D16", "M05"]]]
        self.assertEqual(self.settings["full"], {"finetune": 8})
        parent = self.root / "epoch=020-step=0036140.ckpt"
        parent.touch()
        (self.root / "epoch=025-step=0045175.ckpt").touch()
        devices = {}
        for gpu, groups in enumerate(expected):
            q = self.queue(gpu)
            self.assertEqual(self.settings[f"gpu{gpu}"], groups)
            pairs, barrier = [], Barrier(2)

            def stage(arm, tier, phase, checkpoint):
                name = arm["name"]
                self.assertEqual((tier, phase, checkpoint), ("full", "finetune", parent))
                config = q.stage_config(arm, phase, 8)
                t, dg = config["TRAINER"], config["DGIM"]
                self.assertEqual((t["BATCH_SIZE"], t["OPTIMIZER"], t["SEED"], t["MAX_EPOCHS"],
                                  t["SAVE_EVERY_N_EPOCHS"], t["EARLY_STOP_ENABLED"]),
                                 (4, "adamw", 66, 8, 1, False))
                self.assertEqual(dg["BACKBONE_TYPE"], "LSNet")
                self.assertFalse(dg["FINE"]["NO_GRAD_MATCH"])
                self.assertFalse(config["TEACHER"]["ENABLED"])
                self.assertEqual(dg["FINE_STUDY"]["MODE"], name)
                if name in P20_TEACHERS:
                    self.assertGreater(dg["FINE_STUDY"]["TEACHER_SCALE"], 0.)
                pairs.append(name)
                devices[name] = gpu
                barrier.wait(timeout=5)
                return self.root / name / "epoch=008.ckpt"

            q.stage = stage
            q.run_stages()
            q.run_stages()
            self.assertEqual(len(pairs), 8)
            for j, group in enumerate(groups):
                self.assertCountEqual(pairs[2*j:2*j+2], group)
        self.assertEqual(set(devices), set(self.settings["arms"]))
        for teacher, base in zip(("D13", "D14", "D15", "D16"), ("M01", "M02", "M04", "M12")):
            self.assertEqual(devices[teacher], devices[base])

    def test_resuming_f7_turns_off_fine_cache(self):
        cfg = get_cfg_defaults()
        cfg.TRAINER.STAGE = "finetune"
        cfg.TEACHER.ENABLED = False
        cfg.DGIM.FINE_STUDY.TEACHER_SCHEDULE = self.settings["fine_study"]["TEACHER_SCHEDULE"]
        args = SimpleNamespace(project_paths={}, batch_size=4, num_workers=0)
        for mode in ("M01", "M02", "M04", "M12", *P20_TEACHERS):
            cfg.DGIM.FINE_STUDY.MODE = mode
            dm = MultiSceneDataModule(args, cfg)
            dm.train_dataset = MagicMock()
            dm.train_dataset.__len__.return_value = 8
            for epoch in (5, 6, 7):
                dm.trainer = SimpleNamespace(current_epoch=0,
                                             lightning_module=SimpleNamespace(resume_data_epoch=epoch))
                dm.train_dataloader()
                enabled = mode in P20_TEACHERS and epoch == 5
                dm.train_dataset.set_teacher_enabled.assert_called_with(enabled)
                self.assertEqual(fine_teacher_strength(dm.fine_study, epoch), .5 if enabled else 0.)

    def test_precision_gradients_ignore_injected_gt_and_unusable_pair(self):
        cfg = {k.lower(): v for k, v in self.settings["fine_study"].items()}
        scores = torch.full((5,), .1, requires_grad=True)
        src = torch.zeros(5, 2, requires_grad=True)
        dst = torch.tensor([[3., 4.], [6., 0.], [2., 0.], [8., 0.], [12., 0.]])
        data = dict(T_0to1=torch.eye(3).repeat(2, 1, 1), b_ids=torch.tensor([0, 0, 0, 0, 1]),
                    gt_mask=torch.tensor([False, False, True, True, False]))
        loss = precision_loss(scores, torch.arange(5), src, dst, data, .1, cfg)
        loss.backward()
        self.assertLess(scores.grad[0].item(), 0.)
        self.assertGreater(scores.grad[1].item(), 0.)
        self.assertEqual(scores.grad[2:].tolist(), [0., 0., 0.])
        self.assertIsNone(src.grad)
        self.assertAlmostEqual(data["guide_stats"]["soft_precision"].item(), .5)
        self.assertAlmostEqual(data["guide_stats"]["true_retention"].item(), .5)
        data["gt_mask"].fill_(True)
        self.assertEqual(precision_loss(scores, torch.arange(5), src, dst, data, .1, cfg).item(), 0.)

    def record(self, arm, epoch, **changes):
        metrics = {**self.selection["reference"], **changes}
        metrics.update(sr=metrics["successes"] / 890, pairs=890)
        return dict(arm=arm, epoch=epoch, checkpoint=f"{arm}/epoch={epoch:03d}.ckpt",
                    metrics=metrics, epoch_losses={"loss": .6})

    def test_reference_penalty_and_earlier_tie(self):
        ref = self.selection["reference"]
        same = rank_record(self.record("M01", 1), self.selection)
        self.assertFalse(same["qualified"])
        self.assertEqual(same["score"], 0.)
        bad = rank_record(self.record("M01", 8, pre=ref["pre"] + .01, successes=868,
                                      ncm=ref["ncm"] - 100, rmse_px=ref["rmse_px"] + .05),
                          self.selection)
        self.assertAlmostEqual(bad["score"], -2.)
        ok = rank_record(self.record("M01", 4, pre=.88), self.selection)
        self.assertTrue(ok["qualified"])
        self.assertEqual(choose([{**ok, "epoch": 7}, bad, same, ok]), ok)

    def test_publish_combined_best_separately_from_peak_ignoring_partial_records(self):
        queues = [self.queue(0), self.queue(1)]
        for gpu, r in [(0, self.record("M01", 3, pre=.89)), (1, self.record("M02", 2, pre=.88)),
                       (0, self.record("M01", 8, pre=.93, ncm=900))]:
            folder = queues[gpu].root / r["arm"] / "metrics"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / ("finetune-e%03d.json" % r["epoch"])
            path.write_text(json.dumps(r), encoding="utf8")
            queues[gpu].after_epoch({"name": r["arm"]}, "full", "finetune", r["epoch"], r["checkpoint"])
        (folder / "finetune-e005.json").write_text("{}", encoding="utf8")
        queues[1].after_epoch({"name": "M02"}, "full", "finetune", 2, "F2.ckpt")
        result = json.loads((self.root / "best_epochs.json").read_bytes())
        self.assertEqual(result["best"]["M01"]["epoch"], 3)
        self.assertEqual(result["peak_pre"]["M01"]["epoch"], 8)
        self.assertEqual(result["overall"]["arm"], "M01")
        wb = load_workbook(self.root / "best_epochs.xlsx", read_only=True, data_only=True)
        self.addCleanup(wb.close)
        self.assertEqual(wb["综合最佳"].max_row, 3)
        self.assertEqual(wb["全部轮次"].max_row, 4)
        self.assertEqual(wb["综合最佳"]["B2"].value, 3)
        self.assertEqual(wb["最高 Pre"]["B2"].value, 8)
