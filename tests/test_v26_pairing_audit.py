from pathlib import Path
import unittest

from src.config.paths import load_paths
from tools.verify_v26_pairing import audit


class InitialStateAuditTests(unittest.TestCase):
    def test_actual_v26_yaml_and_every_matcher_constructor(self):
        config = Path(__file__).resolve().parents[1] / 'configs/v26_full.yml'
        report = audit(load_paths(), config, [f'scene/group/{i}.png' for i in range(17)])
        arms = report['arms']
        self.assertEqual((len(arms), report['seed'], report['batch']), (8, 66, 8))
        self.assertEqual(len(set(report['pair_order_sha256_by_epoch_1_based'])), 25)
        self.assertEqual(len({r['head_sha256'] for r in arms.values()}), 1)
        for name in ('r1_orientation', 'r2_cross_scale', 'r3_anti_alias', 'r4_context'):
            self.assertEqual(arms[name]['common_sha256'], arms['repvgg_off']['full_matcher_sha256'])
            self.assertTrue(arms[name]['new_tensors'])
        for name in ('repvgg', 'lsnet'):
            self.assertEqual(arms[name+'_off']['full_matcher_sha256'], arms[name+'_rank']['full_matcher_sha256'])
