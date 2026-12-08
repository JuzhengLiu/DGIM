from collections import Counter
import unittest

from tools.calibrate_v21 import matched_batches
from tools.run_v21 import load_settings


class MatchedCalibrationTest(unittest.TestCase):
    def test_smaller_batch_propagates_through_controls_and_all_b10_transfers(self):
        settings = load_settings()
        measured = Counter()

        def run(case, batch, transfer):
            key = (case, batch, transfer)
            measured[key] += 1
            return {'ok': key != ('B1', 8, None)}

        result = matched_batches(settings['gpu1'], 7, run)
        self.assertEqual({k for k, v in result.items() if v == 8}, {'B0', 'B2', 'B8'})
        for case in ('B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9'):
            self.assertIn((case, 7, None), measured)
        for transfer in ('B4', 'B6', 'B7'):
            self.assertIn(('B10', 7, transfer), measured)
        self.assertEqual(set(measured.values()), {1})

    def test_one_mechanism_moves_other_b10_variants_and_shared_ancestors_to_seven(self):
        settings = load_settings()
        measured = set()

        def run(case, batch, transfer):
            key = (case, batch, transfer)
            measured.add(key)
            return {'ok': key != ('B10', 8, 'B6')}

        result = matched_batches(settings['gpu1'], 7, run)
        self.assertEqual({k for k, v in result.items() if v == 7}, {'B10'})
        self.assertTrue({(case, 7, None) for case in ('B0','B1','B2','B3','B4','B6','B7')} <= measured)
        self.assertTrue({('B10', 7, transfer) for transfer in ('B4','B6','B7')} <= measured)


if __name__ == '__main__':
    unittest.main()
