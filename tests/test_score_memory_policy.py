"""Full-data epoch scoring uses the physical GPU capacity; older scoring retains its budget."""

from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from tools import score_training_epochs as scorer


class ScoreMemoryPolicyTest(unittest.TestCase):
    def run_score(self, board_limit, free_bytes, cuda_error=None):
        process = Mock(pid=123)
        # Poll once during measurement, then observe the normal worker exit in finally.
        code = int(cuda_error is not None)
        process.poll.side_effect = [None, code, code]
        process.wait.return_value = code
        def launch(argv, env):
            self.assertEqual("--worker-physical-memory" in argv, board_limit is None)
            output = Path(argv[argv.index("--output") + 1])
            scorer.atomic_json(output, {"cuda_out_of_memory": cuda_error} if cuda_error else {"metrics": {}})
            return process

        def sleep(seconds):
            self.assertEqual(seconds, .4, "Unexpected retry or wait for memory")

        with ExitStack() as s:
            s.enter_context(patch.object(scorer, "query_card", side_effect=["GPU-1", "32000"]))
            s.enter_context(patch.object(scorer, "available_bytes", return_value=free_bytes))
            s.enter_context(patch.object(scorer, "gpu_processes", return_value=({123: 6_000_000_000}, False)))
            s.enter_context(patch.object(scorer.time, "sleep", side_effect=sleep))
            s.enter_context(patch.object(scorer.subprocess, "Popen", side_effect=launch))
            return scorer.supervised("P3.ckpt", "test.zip", gpu=1, diagnostics=True, board_limit_gb=board_limit)

    def test_physical_mode_records_peak_even_with_no_free_headroom(self):
        result = self.run_score(None, 0)
        self.assertEqual(result["process_peak_GB"], 6)
        self.assertEqual(result["evaluation_board_peak_GB"], 32000 * 2**20 / 1e9)

    def test_hard_budget_rejects_the_same_process_peak(self):
        with self.assertRaisesRegex(MemoryError, "exceeded its inference process memory budget"):
            self.run_score(28.85, 20e9)

    def test_physical_cuda_oom_is_reported_with_the_worker_message(self):
        with self.assertRaisesRegex(MemoryError, "GPU 1: tried to allocate"):
            self.run_score(None, 0, "tried to allocate 64 MiB")


if __name__ == "__main__":
    unittest.main()
