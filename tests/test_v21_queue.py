import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import run_v21 as v


class StudyQueueTest(unittest.TestCase):
    def setUp(self):
        self.settings = v.load_settings()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def queue(self,gpu):
        batches = {case:8 for case in self.settings[f'gpu{gpu}']}
        with patch('tools.paired_experiments.archive_digest',return_value='test'), \
             patch('tools.paired_experiments.query_card',return_value='uuid'):
            return v.V21Queue(self.root,gpu,{'ablation_test_zip':'public.zip'},self.settings,batches)

    def test_all_arms_and_stage_transitions_match_preregistered_study(self):
        for gpu,prefix,size in [(0,'A',10),(1,'B',11)]:
            self.assertEqual(list(self.settings[f'gpu{gpu}']),[prefix+str(i) for i in range(size)])
            for name in self.settings[f'gpu{gpu}']:
                arm = v.make_arm(self.settings,name,8,'B6' if name=='B10' else None)
                pre = v.training_config(self.settings,arm,'study','pretrain',10)
                fine = v.training_config(self.settings,arm,'study','finetune',4)
                self.assertEqual(pre['TRAINER']['OPTIMIZER'],'cadamw')
                self.assertTrue(pre['DATASET']['PAIRED_AUGMENTATION'])
                self.assertTrue(pre['TRAINER']['CHECKPOINT_COARSE'])
                self.assertEqual(pre['TRAINER']['SAVE_EVERY_N_EPOCHS'],1)
                self.assertEqual(pre['TRAINER']['SEED'],66)
                self.assertEqual(pre['DATASET']['EXPOSURE_PROBABILITY'],.25 if name in ('B8','B9') else 0.)
                self.assertEqual(fine['DATASET']['EXPOSURE_PROBABILITY'],0.)
                self.assertFalse(fine['TEACHER']['ENABLED'])
                if name=='B10':
                    self.assertEqual(pre['TEACHER']['MODE'],'decision_rank_rescue')
        with self.assertRaises(ValueError):
            v.make_arm(self.settings,'B10',8)

    def test_selection_gate_and_score_use_only_135_endpoints(self):
        for name,p,succ in [('A0_b8',.8,126),('A7_b8',.9,124),('A8_b8',.8,125)]:
            for stage,epoch in [('pretrain',10),('finetune',4)]:
                pth=v.validation_path(self.root,name,'screen',stage,epoch)
                pth.parent.mkdir(parents=True,exist_ok=True)
                row=dict(successes=succ,pre=p,ncm=555,coarse_recall=p,pre_1px=p,sr=p)
                pth.write_text(json.dumps(dict(clean=row,stress=row)))
        rows={name:v.selection_deltas(self.root,self.settings,name,'A0_b8') for name in ['A7_b8','A8_b8']}
        self.assertFalse(rows['A7_b8']['eligible'])
        self.assertTrue(rows['A8_b8']['eligible'])
        self.assertEqual(v.rank_validation(rows,self.settings['ranking']),['A8_b8','A7_b8'])

    def test_matched_lower_batch_extends_physical_reference_and_same_backbone(self):
        q=self.queue(1)
        q.transfer='B6'
        q.batches['B10']=7
        seen=set()
        def execute(case,batch,tier):
            seen.add((case,batch,tier))
            return True
        with patch.object(q,'execute',side_effect=execute):
            self.assertEqual(q.batch('B10'),7)
            self.assertEqual(q.batch('B3'),8)
            self.assertTrue(q.ensure('B10','deep'))
        for case in ['B0','B1','B2','B3','B6','B10']:
            for tier in ('screen','deep'):
                self.assertIn((case,7,tier),seen)
        self.assertNotIn(('B6',8,'screen'),seen)
        self.assertEqual(q.physical_name('B10'),'B10_B6_b7')

    def test_fallback_exploratory_transfer_is_protect_when_none_pass(self):
        q=self.queue(1)
        chosen=['B7','B6','B4']
        with patch.object(q,'ensure',return_value=True) as work, \
             patch.object(q,'choices',return_value=(chosen,{n:{'eligible':False} for n in chosen})):
            q.run_plan()
        self.assertEqual(q.transfer,'B4')
        self.assertEqual(q.state['selection']['long_arms'],['B0','B1','B2','B3','B4','B10'])
        self.assertTrue(q.state['selection']['exploratory_transfer'])
        self.assertEqual(sum(c.args[1]=='screen' for c in work.call_args_list),11)

    def test_first_two_architectures_one_ablation_and_optional_does_not_clip_short(self):
        q=self.queue(0)
        with patch.object(q,'ensure',return_value=True) as work, \
             patch.object(q,'choices',side_effect=[(['A8','A9','A7'],{}),(['A4','A3','A5','A6'],{})]), \
             patch.object(q,'estimate_extension',return_value=2e6):
            q.run_plan()
        self.assertEqual(q.state['selection']['long_arms'],['A0','A1','A2','A8','A9','A4'])
        self.assertEqual(sum(c.args[1]=='screen' for c in work.call_args_list),10)
        self.assertNotIn('optional_started',q.state)

    def test_memory_replan_preserves_old_folder_and_forces_related_physical_comparisons(self):
        q=self.queue(1)
        with patch.object(q,'stage',side_effect=v.TrainingMemoryLimit('board limit')):
            with self.assertRaises(v.BatchChanged):
                q.execute('B2',8,'deep')
        self.assertIn('B2_b8/deep',q.state['retired'])
        self.assertEqual(q.batch('B3'),7)
        self.assertEqual(q.batch('B1'),8)
        self.assertFalse(q.state['failures'])

    def test_failed_control_blocks_only_dependent_jobs_until_it_can_be_completed(self):
        q = self.queue(1)
        failing = {'B4'}
        executions = []
        def execute(case,batch,tier):
            executions.append(case)
            return case not in failing
        with patch.object(q,'execute',side_effect=execute):
            self.assertFalse(q.ensure('B5','screen'))
            self.assertFalse(q.ensure('B5','deep'))
            self.assertNotIn('B5',executions)
            self.assertEqual(q.state['blocked']['B5_b8/screen'],['B4_b8/screen'])
            self.assertEqual(q.state['blocked']['B5_b8/deep'],['B5_b8/screen'])
            self.assertTrue(q.ensure('B6','screen'))
            failing.clear()
            self.assertTrue(q.ensure('B5','deep'))
        self.assertEqual(q.state['blocked'],{})
        self.assertIn('B5',executions)

    def test_deep_validation_includes_f2_and_f8_and_dir_bootstrap(self):
        self.assertEqual(v.fixed_epochs(self.settings,'screen'),[('pretrain',10),('finetune',4)])
        self.assertEqual(v.fixed_epochs(self.settings,'deep'),[('pretrain',18),('finetune',2),('finetune',8)])
        x = {'ref/a':dict.fromkeys(v.METRICS,2.),'ref/b':dict.fromkeys(v.METRICS,4.)}
        y = {'ref/a':dict.fromkeys(v.METRICS,1.),'ref/b':dict.fromkeys(v.METRICS,3.)}
        self.assertEqual(v.reference_intervals(x,y),dict.fromkeys(v.METRICS,[1.,1.]))

    def test_endpoint_reports_pair_transitions_interactions_and_replay(self):
        from tools.v21_validation import summarize_selection

        q = self.queue(1)
        sample_keys = [f'folder{i//9:02d}/image{i}.png' for i in range(135)]
        for case, pre, minimum in [('B0',.81,19),('B1',.83,19),('B2',.85,19),('B3',.89,20)]:
            name = case+'_b8'
            # The first pair crosses the 20-inlier success threshold only in B3.
            pairs = {key: {'correct_5px':minimum if i==0 else 30, 'matches':40,
                           'correct_1px':20, 'coarse_hits':20,'coarse_gt':30,'rmse_px':0.8}
                     for i,key in enumerate(sample_keys)}
            bit = summarize_selection(pairs)
            day_night = {f'day-night/H/{i}.npy':r for i,r in enumerate(list(pairs.values())[:100])}
            groups = {key:[size,pre,30,size-1,(size-1)/size,.8] for key,size in v.SUBSETS.values()}
            for stage, epoch in v.fixed_epochs(self.settings,'screen'):
                v.atomic_json(v.validation_path(self.root,name,'screen',stage,epoch),{'clean':bit,'stress':bit})
                v.atomic_json(v.score_path(self.root,name,'screen',stage,epoch),
                              {'groups':groups,'diagnostics':{'per_pair':day_night}})

        q.report_case('B0',8,'screen')
        q.report_case('B3',8,'screen')
        path = self.root/'reports'/'B3_b8_screen.json'
        report = v.read_json(path)
        self.assertEqual(len(report['comparisons']),6)
        self.assertEqual({row['reference'] for row in report['comparisons']},{'B0_b8','B1_b8','B2_b8'})
        for row in report['comparisons']:
            self.assertEqual(set(row['metrics']),{*v.SUBSETS,'clean','stress'})
            for condition, size in [('day_night',100),('clean',135),('stress',135)]:
                transitions = row['paired_transitions'][condition]
                self.assertEqual((transitions['gained'],transitions['lost'],transitions['both_success']),
                                 (1,0,size-1))
            self.assertEqual(set(row['dir_bootstrap_delta95']['clean']),set(v.METRICS))
        self.assertEqual(len(report['interactions']),10)
        for row in report['interactions']:
            self.assertEqual(row['effect'],'(B3-B2)-(B1-B0)')
            if row['subset'] in v.SUBSETS:
                self.assertAlmostEqual(row['pre'],.02)
        comparison_file = self.root/'comparison.csv'
        before = comparison_file.read_bytes()
        q.report_case('B3',8,'screen')
        self.assertEqual(before,comparison_file.read_bytes())
        with comparison_file.open(encoding='utf-8-sig',newline='') as f:
            self.assertEqual(len(list(csv.DictReader(f))),40)

    def test_selection_cache_verifies_checkpoint_and_manifest(self):
        q=self.queue(0); ck=self.root/'weights.ckpt'; ck.write_bytes(b'sample')
        v.write_yaml(self.root/'selection_manifest.yml',{'sha256':'s','protocol_sha256':'protocol'})
        dest=v.validation_path(self.root,'A0_b8','screen','pretrain',10)
        dest.parent.mkdir(parents=True)
        rec={'manifest_sha256':'s','protocol_sha256':'protocol','checkpoint':str(ck),'checkpoint_mtime_ns':ck.stat().st_mtime_ns,
             'clean':{'pairs':135},'stress':{'pairs':135}}
        dest.write_text(json.dumps(rec))
        with patch('tools.v21_validation.score_selection') as score:
            q.after_epoch({'name':'A0_b8'},'screen','pretrain',10,ck)
            score.assert_not_called()
            rec['checkpoint_mtime_ns']-=1; dest.write_text(json.dumps(rec))
            q.after_epoch({'name':'A0_b8'},'screen','pretrain',10,ck)
            score.assert_called_once()
            rec.update(checkpoint_mtime_ns=ck.stat().st_mtime_ns,protocol_sha256='different')
            dest.write_text(json.dumps(rec))
            q.after_epoch({'name':'A0_b8'},'screen','pretrain',10,ck)
            self.assertEqual(score.call_count,2)

    def test_pilot_manifest_compatibility_validates_both_pair_list_and_stress(self):
        from tools.v21_validation import fingerprint
        pilot_dir = self.root/'pilot'
        pilot_dir.mkdir()
        pairs = ['a.png']
        data = {'pairs':pairs,'stress':{'gamma':2.0},'sha256':fingerprint(pairs),'training_sha256':'t'}
        v.write_yaml(pilot_dir/'selection_manifest.yml',data)
        receipt = {'subset_sha256':'t','validation_manifest_sha256':data['sha256']}
        subset = {'selection_sha256':'t'}
        expected = fingerprint({'pairs':pairs,'stress':data['stress']})
        original = pilot_dir/'calibration.yml'
        self.assertEqual(v.verify_calibration_manifests(receipt,subset,data,original),expected)
        new = {**receipt,'validation_protocol_sha256':expected}
        self.assertEqual(v.verify_calibration_manifests(new,subset,data,None),expected)
        for sel in ({**data,'stress':{'gamma':1.9}},{**data,'sha256':'other'}):
            with self.assertRaises(ValueError):
                v.verify_calibration_manifests(receipt,subset,sel,original)
        with self.assertRaises(ValueError):
            v.verify_calibration_manifests(new,{'selection_sha256':'wrong'},data,None)

    def test_pre_teacher_epochs_verify_paired_pixels_and_record_loss_drifts(self):
        q = self.queue(1)
        a,b = 'a'*64,'b'*64
        for name,sig,loss in [('B8_b8',a,.3),('B9_b8',a,.31)]:
            for epoch in [1,2]:
                v.atomic_json(v.score_path(self.root,name,'screen','pretrain',epoch),
                              {'epoch_losses':{'loss_match':loss,'loss_teacher':0.}})
            (self.root/name/'pretrain.txt').write_text(
                f'Epoch 1 first batch pairs and student pixels SHA256 {sig}\n'
                f'Epoch 2 first batch pairs and student pixels SHA256 {sig}\n')
        arm = {'name':'B9_b8','batch':8}
        q.after_epoch(arm,'screen','pretrain',1,None)
        receipt = v.read_json(self.root/'B9_b8/paired_inputs/pretrain-e001.json')
        self.assertEqual(receipt['reference'],'B8_b8')
        self.assertTrue(receipt['matching_inputs'])
        self.assertAlmostEqual(receipt['delta_match_loss'],.01)
        (self.root/'B9_b8/pretrain.txt').write_text(f'Epoch 2 first batch pairs and student pixels SHA256 {b}\n')
        with self.assertRaisesRegex(ValueError,'student images differ'):
            q.after_epoch(arm,'screen','pretrain',2,None)
