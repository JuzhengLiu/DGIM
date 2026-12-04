"""The full-data control must publish a score before moving to the next epoch."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from openpyxl import load_workbook
from tools import train_repvit_control as control
from tools import score_training_epochs as scorer


class RepViTControlTest(unittest.TestCase):
    def test_epoch_order_and_checkpoint_handoff(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            paths = {'checkpoint_dir': str(root/'ckpts'), 'ablation_test_zip': 'test.zip'}
            settings = control.read_yaml(control.REPO/'configs/repvit_control.yml')
            self.assertEqual((settings['TRAINER']['MAX_EPOCHS'], settings['TRAINER']['BATCH_SIZE']), (25, 3))
            settings['TRAINER']['MAX_EPOCHS'] = 2
            seen = []
            completed = {}

            def train(args, **kwargs):
                stage = args[args.index('--stage') + 1]
                epoch = int(args[args.index('--stop-after-epoch') + 1])
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], 'GPU-card1')
                cfg = control.read_yaml(Path(args[args.index('--config') + 1]))
                self.assertEqual(cfg['TRAINER']['MAX_EPOCHS'], 2)
                self.assertFalse(cfg['TEACHER']['ENABLED'])
                if seen:
                    with (root/'epoch_metrics.xlsx').open('rb') as f:
                        book = load_workbook(f, read_only=True)
                        self.assertEqual(book['逐轮结果'].max_row - 1, len(completed))
                        book.close()
                if epoch > 1:
                    self.assertEqual(Path(args[args.index('--resume')+1]), completed[stage,epoch-1])
                elif stage == 'finetune':
                    self.assertIn('--fresh', args)
                    self.assertEqual(Path(args[args.index('--pretrained')+1]), completed['pretrain',2])
                ckpt = root/'ckpts'/control.ARM/stage/root.name/f'epoch={epoch:03}-step={epoch}.ckpt'
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                ckpt.touch()
                completed[stage,epoch] = ckpt
                seen.append(('train',stage,epoch))

            def score(checkpoint, archive, output, sha, gpu):
                self.assertEqual(gpu, 1)
                if output.is_file():
                    return json.loads(output.read_text())
                stage = output.parent.name
                epoch = int(output.stem.split('-')[1])
                values = [890, .8, 1000., 801, .9, 2.5]
                record = {'run': root.name, 'arm': control.ARM, 'stage': stage, 'epoch': epoch, 'batch':3,
                          'teacher': {'ENABLED':False}, 'optimizer':'cadamw', 'checkpoint':str(checkpoint),
                          'zip_sha256':sha, 'device':'GPU-card1', 'groups':{'ALL/ALL':values},
                          'metrics':dict(zip(scorer.METRICS, values))}
                output.parent.mkdir(exist_ok=True, parents=True)
                output.write_text(json.dumps(record))
                seen.append(('score',stage,epoch))
                return record

            def run_stages():
                previous = None
                for stage in ('pretrain','finetune'):
                    cfg = control.stage_config(settings,stage,root.name)
                    previous = control.run_stage(root,paths,stage,cfg,
                                                 {'CUDA_VISIBLE_DEVICES':'GPU-card1'}, 'sha', previous)
            with patch.object(control.subprocess, 'run', side_effect=train), patch.object(control, 'score_one', side_effect=score):
                run_stages()
                first = list(seen)
                self.assertEqual(first,[(action,s,e) for s in ('pretrain','finetune')
                                        for e in (1,2) for action in ('train','score')])
                (root/'epoch_metrics.xlsx').unlink()
                run_stages()
                self.assertEqual(seen, first)
                self.assertTrue((root/'epoch_metrics.xlsx').is_file())

    def test_score_memory_query_uses_selected_physical_device(self):
        with patch.object(scorer.subprocess, 'check_output', return_value='4500\n') as query:
            self.assertEqual(scorer.available_bytes(1), 4500 * 2 ** 20)
        self.assertEqual(query.call_args.args[0][:3], ['nvidia-smi','-i','1'])


if __name__ == '__main__':
    unittest.main()
