import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openpyxl import load_workbook

from tools.epoch_workbook import publish_epoch_workbook


class EpochWorkbookTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def score(self, location, arm, stage, epoch):
        data = {
            "arm": arm, "run": "run-1", "stage": stage, "epoch": epoch,
            "parent": None, "checkpoint": f"/checkpoint/{stage}/{epoch}.ckpt",
            "batch": 8, "optimizer": "cadamw",
            "teacher": {"MODE": "local_affinity", "ENABLED": stage == "pretrain", "WEIGHT": .03,
                        "RAMP_EPOCHS": 3, "STOP_EPOCH": 8},
            "device": "GPU-id", "zip_sha256": "test-hash", "checkpoint_sha256": "weight-hash",
            "process_peak_GB": 2.39,
            "groups": {"ALL/ALL": [890, .8, 1300, 880, 880/890, 2.5],
                       "proposed_test_dataset/ALL": [290, .9, 1800, 288, 288/290, 2.4]},
        }
        path = self.root / location
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_all_epochs_and_same_checkpoint_after_restart(self):
        target = publish_epoch_workbook(self.root)
        stage1 = self.score("control_s66/metrics/pretrain-e001.json", "control_s66", "pretrain", 1)
        stage2 = self.score("control_s66/metrics/finetune-e001.json", "control_s66", "finetune", 1)
        publish_epoch_workbook(self.root, required=stage2)
        # Simulate losing only the derived Excel file. The completed score records survive.
        target.unlink()
        publish_epoch_workbook(self.root, required=stage1)
        publish_epoch_workbook(self.root, required=stage2)
        with target.open("rb") as stream:
            book = load_workbook(stream)
            total = book["逐轮结果"]
            self.assertEqual(total.max_row, 3)
            self.assertEqual((total["B2"].value, total["B3"].value), ("预训练", "微调"))
            self.assertEqual((total["D2"].value, total["E2"].value, total["E2"].number_format),
                             (890, .8, "0.00%"))
            self.assertEqual(book["分组评测"]["F2"].value, 290)
            self.assertEqual(book["训练与权重"]["G3"].value, "关闭")
            book.close()

    def test_control_paths_and_corrupt_record_isolation(self):
        valid = self.score("scores/pretrain/epoch-001.json", "repvit", "pretrain", 1)
        broken = valid.with_name("epoch-002.json")
        broken.write_text("{", encoding="utf-8")
        target = publish_epoch_workbook(self.root, required=valid)
        with self.assertRaises(ValueError):
            publish_epoch_workbook(self.root, required=broken)
        with target.open("rb") as stream:
            book = load_workbook(stream, read_only=True)
            self.assertEqual(book["逐轮结果"].max_row, 2)
            self.assertEqual(book["评测文件异常"].max_row, 2)
            book.close()

    def test_v21_guidance_configuration_and_flow_means(self):
        new = self.score("B6_b8/metrics/pretrain-e005.json", "B6_b8", "pretrain", 5)
        old = self.score("B6_b8/metrics/pretrain-e001.json", "B6_b8", "pretrain", 1)
        data = json.loads(new.read_text())
        data["teacher"].update(MODE="decision_rank_rescue", RESCUE_WEIGHT=.005, PROTECT_FACTOR=.25)
        data.update(seed=66, paired_augmentation=True, exposure_probability=0,
                    epoch_losses={"guide/rescue_points": 1.5, "guide/rescue_loss": 2.3,
                                  "guide/exposure_fraction": 0},
                    diagnostics={"mean_coarse_top1_truth": 25.75, "mean_coarse_above_truth": 22.5,
                                 "mean_coarse_hits": 21, "mean_fine_windows": 72.6,
                                 "mean_retained_windows": 50.8, "mean_correct_5px": 24.8})
        new.write_text(json.dumps(data), encoding="utf-8")
        book = load_workbook(publish_epoch_workbook(self.root, required=old))
        self.addCleanup(book.close)
        summary, configs = book["逐轮结果"], book["训练与权重"]
        values = {cell.value: summary.cell(3, cell.column) for cell in summary[1]}
        self.assertEqual(values["guide/rescue_points"].value, 1.5)
        self.assertEqual(values["guide/rescue_loss"].value, 2.3)
        self.assertEqual(values["guide/exposure_fraction"].number_format, "0.00%")
        self.assertEqual(values["平均进入细匹配窗口数"].value, 72.6)
        self.assertEqual(values["平均过阈值第一名粗真值数"].value, 22.5)
        self.assertIsNone(summary.cell(2, values["平均过阈值第一名粗真值数"].column).value)
        by_header = dict(zip(next(configs.values), list(configs.values)[2]))
        self.assertEqual(by_header["训练种子"], 66)
        self.assertIs(by_header["同样本同轮配对增强"], True)
        self.assertEqual(by_header["单侧曝光扰动概率"], 0)
        self.assertEqual(by_header["补救项峰值权重"], .005)
        self.assertIsNone(by_header["保护图对排序系数"])

    def test_failed_publication_keeps_previous_workbook(self):
        target = publish_epoch_workbook(self.root)
        before = target.read_bytes()
        current = self.score("scores/pretrain/epoch-001.json", "repvit", "pretrain", 1)
        with patch("tools.epoch_workbook.os.replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                publish_epoch_workbook(self.root, required=current)
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(list(self.root.glob("*.xlsx")), [target])


if __name__ == "__main__":
    unittest.main()
