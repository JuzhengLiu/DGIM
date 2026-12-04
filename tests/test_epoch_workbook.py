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
