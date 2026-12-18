"""The four P20 arms inherit N03's protocol and use the fine teacher only."""

from unittest import TestCase

from src.config.fine_study import LOCAL_GEOMETRY, P20_STUDIES, V33_STUDIES, fine_teacher_strength
from src.config.paths import load_paths
from tools.run_v22 import load_settings
from tools.run_v30 import REPO
from tools.run_v33 import P20Queue


class V33QueueTests(TestCase):
    def test_all_four_finetunes_use_the_n03_settings_and_cache_schedule(self):
        paths = load_paths()
        queue = P20Queue.__new__(P20Queue)
        queue.settings = load_settings(paths, REPO / "configs/v32_full.yml")
        reference = queue.stage_config({"name": "N03"}, "finetune", 8)
        queue.settings = settings = load_settings(paths, REPO / "configs/v33_full.yml")
        self.assertEqual(settings["full"], {"finetune": 8})
        self.assertCountEqual(settings["arms"], V33_STUDIES)
        self.assertFalse(queue.enforce_board_limit)
        for lane, pair in [("gpu0", ["T1", "T2"]), ("gpu1", ["T3", "T4"])]:
            self.assertEqual(settings[lane], [pair])
            for name in pair:
                with self.subTest(arm=name):
                    self.assertIn(name, LOCAL_GEOMETRY)
                    self.assertIn(name, P20_STUDIES)
                    self.assertEqual(settings["arms"][name]["parent_epoch"], 20)
                    cfg = queue.stage_config({"name": name}, "finetune", 8)
                    fine = cfg["DGIM"]["FINE_STUDY"]
                    self.assertFalse(cfg["TEACHER"]["ENABLED"])
                    self.assertEqual([fine_teacher_strength(fine, e) for e in range(8)],
                                     [.5, 1., 1., 1., 1., .5, 0., 0.])
                    reference["DGIM"]["FINE_STUDY"]["MODE"] = name
                    reference["TRAINER"].update(EXP_NAME=name, RUN_NAME=lane)
                    self.assertEqual(cfg, reference)
