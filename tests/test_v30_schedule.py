"""Verify the schedule across per-epoch restarts and in the Excel export."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock

from src.config.default import get_cfg_defaults
from src.config.fine_study import fine_teacher_strength
from src.lightning.data import MultiSceneDataModule
from tools.epoch_workbook import _rows


class FineTeacherScheduleTests(TestCase):
    def test_resumed_epoch_controls_cache_and_export(self):
        cfg = get_cfg_defaults()
        cfg.TRAINER.STAGE = "finetune"
        cfg.TEACHER.ENABLED = False
        args = SimpleNamespace(project_paths={}, batch_size=4, num_workers=0)
        for mode in ("L2", "L6", "L7", "L8"):
            cfg.DGIM.FINE_STUDY.MODE = mode
            module = MultiSceneDataModule(args, cfg)
            module.train_dataset = MagicMock()
            module.train_dataset.__len__.return_value = 8
            schedule = [0.] * 8 if mode == "L2" else [.5, 1., 1., 1., 1., .5, 0., 0.]
            for epoch, weight in enumerate(schedule):
                with self.subTest(mode=mode, epoch=epoch):
                    module.trainer = SimpleNamespace(
                        current_epoch=0, lightning_module=SimpleNamespace(resume_data_epoch=epoch))
                    module.train_dataloader()
                    self.assertEqual(module.train_dataset.epoch, epoch)
                    module.train_dataset.set_teacher_enabled.assert_called_with(weight > 0)
                    self.assertEqual(fine_teacher_strength(module.fine_study, epoch), weight)
                    row = _rows(dict(stage="finetune", epoch=epoch + 1, arm=mode,
                                     groups={"ALL/ALL": [890, .8, 1000, 800, .9, 2.]},
                                     teacher={"ENABLED": False}, run="gpu0", batch=4,
                                     optimizer="adamw", fine_study=module.fine_study,
                                     checkpoint="F.ckpt", zip_sha256="test"))[-1]
                    self.assertEqual(row[-2:], (mode, weight))
                    self.assertEqual("DINOv3" in row[6], weight > 0)
