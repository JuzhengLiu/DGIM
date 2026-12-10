import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.teacher_pair_pilot import pilot_manifest, publish_paired


class TeacherPairPilotTests(unittest.TestCase):
    def test_subset_is_stratified_and_independent_of_input_order(self):
        targets = [f'scene/{group}/{i}.png' for group, n in [('A', 40), ('B', 20), ('C', 10)]
                   for i in range(n)]
        subset = pilot_manifest(targets, 14, 66)
        self.assertEqual(subset, pilot_manifest(targets[::-1], 14, 66))
        self.assertEqual(len(set(subset['targets'])), 14)
        self.assertEqual(Counter(t.split('/')[1] for t in subset['targets']), {'A': 8, 'B': 4, 'C': 2})
        self.assertNotEqual(subset['selection_sha256'], pilot_manifest(targets, 14, 67)['selection_sha256'])

    def test_publish_checks_pre_activation_epochs_and_reports_active_differences(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for arm in ('convnext_large', 'vith16plus'):
                folder = root / arm / arm / 'metrics'
                folder.mkdir(parents=True)
                for epoch in (1, 2, 3):
                    pre = 0.625 if arm == 'vith16plus' and epoch == 3 else 0.5
                    rec = dict(epoch=epoch, stage='pretrain', checkpoint=f'{arm}-{epoch}.ckpt',
                               metrics=dict(pre=pre, ncm=25, successes=8, sr=.8, rmse_px=1.5),
                               epoch_losses=dict(loss_teacher=0.0, loss_match=1.0))
                    (folder / f'e{epoch}.json').write_text(json.dumps(rec), encoding='utf-8')
            publish_paired(root)
            rows = json.loads((root / 'comparison.json').read_text(encoding='utf-8'))
            self.assertEqual([r['vit_minus_convnext']['pre'] for r in rows], [0, 0, .125])
            for epoch in (1, 2):
                with self.subTest(epoch=epoch):
                    p = root / 'vith16plus' / 'vith16plus' / 'metrics' / f'e{epoch}.json'
                    original = p.read_text(encoding='utf-8')
                    changed = json.loads(original)
                    changed['epoch_losses']['loss_match'] += .01
                    p.write_text(json.dumps(changed), encoding='utf-8')
                    with self.assertRaisesRegex(RuntimeError, f'P{epoch}'):
                        publish_paired(root)
                    p.write_text(original, encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
