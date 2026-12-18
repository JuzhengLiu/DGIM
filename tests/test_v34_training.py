"""D13 controls differ only in their intended factors and keep raw-pixel metrics."""

import io
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.config.paths import load_paths
from src.config.training import load_stage_config
from tools.run_v22 import load_settings, spec
from tools.run_v28 import build_stage_config
from tools.run_v31 import P20Queue
from tools.run_v34_train import REPO, StudyQueue, build_config
from tools.score_repvgg_ablation import coarse_truth, score
from tools.teacher_sweep import write_yaml


class V34Tests(TestCase):
    def setUp(self):
        self.paths = load_paths()
        self.settings = load_settings(self.paths, REPO / "configs/v34_train.yml")

    def resolved(self, cfg):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "stage.yml"
            write_yaml(path, cfg)
            return load_stage_config(self.paths, cfg["TRAINER"]["STAGE"], stage_config=str(path))

    def test_only_intended_factors_change(self):
        reference = P20Queue.__new__(P20Queue)
        reference.settings = load_settings(self.paths, REPO / "configs/v31_full.yml")
        d13 = self.resolved(reference.stage_config({"name": "D13"}, "finetune", 8))
        self.assertEqual(self.settings["report_epoch"], 6)
        self.assertTrue(StudyQueue.enforce_board_limit)
        for name, option in self.settings["arms"].items():
            arm = spec(self.settings, name, option["batch"])
            cfg = self.resolved(build_config(self.settings, arm, "gpu0", "finetune", 8))
            expected = d13.clone()
            expected.TRAINER.EXP_NAME = name
            expected.DATASET.MGDPT_IMG_RESIZE = 256 if name == "Z256" else 512
            study = expected.DGIM.FINE_STUDY
            study.MODE = name if name.startswith("W") else "D13"
            study.GEO_NEGATIVE_LIMIT = {"P08": .8, "P40": 4.}.get(name, 2.4)
            self.assertEqual(option["parent_epoch"], 20)
            self.assertEqual(cfg, expected)

        a3 = load_settings(self.paths, REPO / "configs/v29_full.yml")
        expected = self.resolved(build_stage_config(a3, "lsnet_b4", "pretrain", 20))
        expected.TRAINER.EXP_NAME = "Z256"
        expected.DATASET.MGDPT_IMG_RESIZE = 256
        pre = build_config(self.settings, spec(self.settings, "Z256", 4), "gpu1", "pretrain", 20)
        self.assertEqual(self.resolved(pre), expected)

    def test_256_handoff_always_starts_from_its_own_pretrain(self):
        queue = StudyQueue.__new__(StudyQueue)
        queue.settings = self.settings
        queue.prepare_cache, queue.save = Mock(), Mock()
        queue.state = {"completed": {}}
        queue.stage = Mock(side_effect=["own_pretrain", "own_finetune"])
        self.assertEqual(queue.finetune("Z256"), "own_finetune")
        queue.prepare_cache.assert_called_once()
        self.assertEqual(queue.stage.call_args_list[0].args[1:], ("full", "pretrain"))
        self.assertEqual(queue.stage.call_args_list[1].args[1:], ("full", "finetune", "own_pretrain"))

    def test_coordinates_and_homography_in_the_same_frame(self):
        scale = torch.tensor([[2., 2.]])
        batch = dict(hw0_c=(2, 2), hw1_c=(2, 2), hw0_i=(16, 16), scale0=scale, scale1=scale)
        h = np.eye(3)
        h[0, 2] = 16.
        np.testing.assert_array_equal(coarse_truth(batch, h), [1, 11])
        content = io.BytesIO()
        np.save(content, h)
        archive = Mock()
        archive.read.return_value = content.getvalue()
        def matcher(pair):
            pair["mkpts0_f"] = torch.zeros(21, 2)
            pair["mkpts1_f"] = torch.tensor([[8., 0.]]).repeat(21, 1) * pair["scale1"]
            pair["mconf_f"] = torch.ones(21)
        matcher.training_image_size = 256
        mod = "tools.score_repvgg_ablation."
        with patch(mod+"load_matcher", return_value=matcher), patch(mod+"configure_determinism"), \
                patch(mod+"read_gray", return_value=torch.zeros((1, 1, 256, 256))) as read:
            result = score("test.ckpt", archive, [PurePosixPath("dataset/scene/sample/01.npy")])
        self.assertEqual([c.args[-1] for c in read.call_args_list], [256, 256])
        self.assertEqual(result["ALL", "ALL"], [1, 1., 21., 1, 1., 0.])
