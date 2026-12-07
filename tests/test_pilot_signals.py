import tempfile
import unittest

from torch.utils.tensorboard import SummaryWriter
from tools.pilot_signals import read_pilot_signals


class TestPilotSignals(unittest.TestCase):
    def test_pilot_requires_observed_method_activity(self):
        with tempfile.TemporaryDirectory() as tmp:
            with SummaryWriter(tmp) as writer:
                for tag,value in {"train/epoch_loss":1.2, "train/epoch_loss_match":1.2,
                                  "train/epoch_loss_teacher":0., "guide/trusted_fraction":.4,
                                  "guide/window_fraction":.25}.items():
                    writer.add_scalar(tag,value,5)
            self.assertEqual(read_pilot_signals(tmp,"decision_windows")["guide/window_fraction"],.25)
            with self.assertRaises(ValueError):
                read_pilot_signals(tmp,"decision_rank")
            with self.assertRaises(ValueError):
                read_pilot_signals(tmp,None)

    def test_no_teacher_finite_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            with SummaryWriter(tmp) as writer:
                for k in ("loss","loss_match","loss_teacher"):
                    writer.add_scalar(f"train/epoch_{k}",0. if k.endswith("teacher") else 1.,0)
            self.assertEqual(read_pilot_signals(tmp)["train/epoch_loss"],1.)
            with SummaryWriter(tmp) as writer:
                writer.add_scalar("train/epoch_loss",float("nan"),1)
            with self.assertRaisesRegex(ValueError,"Non-finite"):
                read_pilot_signals(tmp)
