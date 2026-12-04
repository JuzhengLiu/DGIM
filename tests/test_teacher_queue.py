"""CPU-only regression cases for promoting a new job and signaling the old one."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.score_training_epochs import BASELINE, GUIDED, switch_decision


def scores(guided, baseline_epochs=None):
    baseline_epochs = baseline_epochs or list(range(1, len(guided) + 1))
    epochs = {GUIDED: list(range(1, len(guided) + 1)), BASELINE: baseline_epochs}
    records = []
    for arm in (BASELINE, GUIDED):
        for e in epochs[arm]:
            pre, ncm = (.80, 1000) if arm == BASELINE else guided[e - 1]
            records.append({"run": "this_run", "stage": "finetune", "arm": arm, "epoch": e,
                            "groups": {"ALL/ALL": [890, pre, ncm, 800, 800 / 890, 2.]},
                            "zip_sha256": "archive_a"})
    return records, epochs


class SwitchEvidenceTests(unittest.TestCase):
    def test_pid_must_still_match_after_opening_pidfd(self):
        from tools import guided_process

        repo, run = Path("/repo"), Path("/logs/run")
        for same_process in (False, True):
            with self.subTest(same_process=same_process), \
                 patch.object(guided_process.os, "pidfd_open", create=True, return_value=88) as opened, \
                 patch.object(guided_process, "matches", return_value=same_process) as check, \
                 patch.object(guided_process.os, "close") as close, \
                 patch.object(guided_process.signal, "pidfd_send_signal", create=True) as send:
                self.assertEqual(guided_process.signal_if_matching(repo, run, "GPU-1", 92), same_process)
                opened.assert_called_once_with(92)
                check.assert_called_once_with(repo, run, "GPU-1", 92)
                if same_process:
                    send.assert_called_once_with(88, guided_process.signal.SIGTERM)
                else:
                    send.assert_not_called()
                close.assert_called_once_with(88)

    def test_at_threshold_and_strict_majority(self):
        for values, expected in [
            ([(.75, 900)], False),
            ([(.75, 900), (.75, 900)], True),
            ([(.80, 1000), (.75, 900)], False),
            ([(.75, 900), (.75, 900), (.80, 1000)], False),
            ([(.80, 1000), (.75, 900), (.75, 900)], True),
            ([(.7501, 900), (.75, 900)], False),
            ([(.75, 901), (.75, 900)], False),
        ]:
            with self.subTest(values=values):
                records, epochs = scores(values)
                self.assertEqual(switch_decision(records, epochs, "this_run")["switch_gpu1"], expected)

    def test_reject_newer_unpaired_epoch_unscored_epoch_and_wrong_provenance(self):
        records, epochs = scores([(.70, 800)] * 3)
        for change in ("unpaired", "missing", "stage", "hash", "arm_run", "conflict"):
            with self.subTest(change=change):
                rows = [dict(row) for row in records]
                available = {arm: list(ep) for arm, ep in epochs.items()}
                if change == "unpaired":
                    available[GUIDED].append(4)
                elif change == "missing":
                    rows.pop()
                elif change == "stage":
                    rows[-1]["stage"] = "pretrain"
                elif change == "hash":
                    rows[-1]["zip_sha256"] = "other_test"
                elif change == "arm_run":
                    rows[-1]["run"] = "old_run"
                elif change == "conflict":
                    rows.append({**rows[-1], "groups": {"ALL/ALL": [890, .81, 990, 800, .9, 2.]}})
                self.assertFalse(switch_decision(rows, available, "this_run")["switch_gpu1"])


@unittest.skipUnless(sys.platform == "linux", "The production queue uses Linux tmux, /proc and pidfds")
class QueueLifecycleTests(unittest.TestCase):
    def setUp(self):
        from tools import queue_teacher_experiments as queue

        self.queue = queue
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "this_run"
        self.out = self.root / "queue"
        self.run.mkdir()
        self.out.mkdir()

    def mark_finished(self, arm):
        directory = self.run / arm
        directory.mkdir()
        (directory / "finetune.yml").write_text("TRAINER: {MAX_EPOCHS: 25}")
        weight = self.root / "ckpts" / arm / "finetune" / self.run.name / "epoch=025-step=100.ckpt"
        weight.parent.mkdir(parents=True)
        weight.touch()
        (directory / "finetune-checkpoint.txt").write_text(str(weight))
        (directory / "train.exit").write_text("0")
        (directory / "score.exit").write_text("0")
        return weight

    def test_final_marker_requires_matching_run_stage_and_epoch(self):
        weight = self.mark_finished(GUIDED)
        self.assertTrue(self.queue.final_epoch(self.run, GUIDED))
        wrong = weight.parent / "epoch=024-step=99.ckpt"
        wrong.touch()
        (self.run / GUIDED / "finetune-checkpoint.txt").write_text(str(wrong))
        self.assertFalse(self.queue.final_epoch(self.run, GUIDED))

    def test_natural_completion_uses_free_gpu_without_signal(self):
        self.mark_finished(GUIDED)
        with patch.object(self.queue, "signal_guided") as signal_guided, \
             patch.object(self.queue, "compute_pids", return_value=[]), \
             patch.object(self.queue.time, "sleep"), \
             patch.object(self.queue, "run_control") as run_control:
            self.queue.control_after_decision(self.run, self.out, after_finish=True)
        signal_guided.assert_not_called()
        run_control.assert_called_once_with(self.out)

    def test_live_archive_rejects_old_run_or_new_teacher_epoch(self):
        rows, epochs = scores([(.70, 800)] * 2)
        decision = switch_decision(rows, epochs, self.run.name)
        directories = {}
        for arm in (BASELINE, GUIDED):
            folder = self.root / "ckpts" / arm / "finetune" / self.run.name
            folder.mkdir(parents=True)
            directories[arm] = folder
            for epoch in epochs[arm]:
                (folder / f"epoch={epoch:03d}-step={epoch}.ckpt").touch()
        with patch.object(self.queue, "load_paths", return_value={"checkpoint_dir": self.root / "ckpts"}):
            self.assertTrue(self.queue.evidence_current(self.run, decision))
            self.assertFalse(self.queue.evidence_current(self.run, {**decision, "run": "previous_run"}))
            (directories[GUIDED] / "epoch=003-step=3.ckpt").touch()
            self.assertFalse(self.queue.evidence_current(self.run, decision))
            (directories[BASELINE] / "epoch=003-step=3.ckpt").touch()
            self.assertFalse(self.queue.evidence_current(self.run, decision))

            with patch.object(self.queue, "gpu_uuid", return_value="GPU-1"), \
                 patch.object(self.queue, "compute_pids", return_value=[92]), \
                 patch.object(self.queue, "guided_process", return_value=True), \
                 patch.object(self.queue.subprocess, "check_output") as helper:
                self.assertIsNone(self.queue.signal_guided(self.run, decision))
                helper.assert_not_called()


if __name__ == "__main__":
    unittest.main()
