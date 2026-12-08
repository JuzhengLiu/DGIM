"""Run one v21 GPU queue: paired BIT selection, full public reporting, serial training."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from tools.paired_experiments import (
    Queue, TrainingMemoryLimit, experiment_name, load_experiment_settings, make_arm_config, score_path,
)
from tools.score_training_epochs import atomic_json
from tools.teacher_sweep import build_subset, read_yaml, run_lock, write_yaml
from tools.teacher_sweep_results import METRICS, SUBSETS


def load_settings(config=None):
    return load_experiment_settings(config or REPO / 'configs/v21_experiments.yml')


def make_arm(settings, name, batch, transfer=None):
    gpu = 0 if name.startswith('A') else 1
    specs = settings[f'gpu{gpu}']
    spec = specs[name]
    if name == 'B10' and transfer not in spec['transfer_from']:
        raise ValueError('B10 requires one of B4, B6, B7 as the selected intervention')
    mode = specs[transfer].get('mode') if name == 'B10' else spec.get('mode')
    teacher = {'ENABLED': False, 'WEIGHT': 0.0}
    if mode:
        teacher = {'ENABLED': True, 'MODE': mode, **settings['decision_schedule']}
    return {'name': name, 'batch': batch, 'backbone': spec['backbone'], 'teacher': teacher,
            'exposure': spec.get('exposure', 0.0)}


def training_config(settings, arm, run_name, stage, epochs):
    cfg = make_arm_config(settings, arm, run_name, stage, epochs)
    cfg['DATASET'].update(settings['study_dataset'],
                          EXPOSURE_PROBABILITY=arm['exposure'] if stage == 'pretrain' else 0.0)
    return cfg


def reference_ids(case, transfer=None):
    if case.startswith('A'):
        return ['A0','A1','A2'][:min(int(case[1:]), 3)]
    return {
        'B0': [], 'B1': ['B0'], 'B2': ['B0'], 'B3': ['B0','B1','B2'],
        'B4': ['B0','B1'], 'B5': ['B0','B1','B4'], 'B6': ['B0','B1'],
        'B7': ['B0','B1'], 'B8': ['B0'], 'B9': ['B0','B1','B8'],
        'B10': ['B0','B1','B2','B3',transfer],
    }[case]


def arm_name(case, batch, transfer=None):
    return f'B10_{transfer}_b{batch}' if case == 'B10' else f'{case}_b{batch}'


def fixed_epochs(settings, tier):
    p, f = settings[tier]['pretrain'], settings[tier]['finetune']
    fine = sorted({2,f}) if tier == 'deep' and f >= 2 else [f]
    return [('pretrain', p), *(('finetune', e) for e in fine)]


def validation_path(root, name, tier, stage, epoch):
    return root / experiment_name(name, tier, stage) / 'validation' / f'{stage}-e{epoch:03d}.json'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def selection_deltas(root, settings, name, reference):
    records = {}
    for stage, epoch in fixed_epochs(settings,'screen'):
        candidate = read_json(validation_path(root,name,'screen',stage,epoch))
        control = read_json(validation_path(root,reference,'screen',stage,epoch))
        for subset, keys in [('clean',['successes','pre','ncm','coarse_recall','pre_1px']),
                             ('stress',['sr'])]:
            records.update({f'{stage}_{subset}_{k}': candidate[subset][k] - control[subset][k] for k in keys})
    return {
        'eligible': records['finetune_clean_successes'] >= -settings['validation_success_tolerance']
                    and records['finetune_clean_pre'] >= 0 and records['finetune_clean_ncm'] >= 0,
        'pretrain_coarse_recall':records['pretrain_clean_coarse_recall'],
        'finetune_pre_1px':records['finetune_clean_pre_1px'], 'stress_sr':records['finetune_stress_sr'],
        'finetune_pre':records['finetune_clean_pre'], 'finetune_ncm':records['finetune_clean_ncm'],
        'success_difference':records['finetune_clean_successes'], 'control':reference, 'run':name,
    }


def rank_validation(values, metrics):
    """Gate first, then combine metric ranks to keep counts and fractions comparable."""
    def priority(name):
        row = values[name]
        ranks = [sum(v[m] > row[m] for v in values.values()) for m in metrics]
        return (not row['eligible'], sum(ranks), max(ranks), *ranks, name)
    return sorted(values, key=priority)


def evaluation_sets(public, validation):
    views = {}
    for subset,(key,pairs) in SUBSETS.items():
        n,pre,ncm,successes,sr,rmse = public['groups'][key]
        if n != pairs:
            raise ValueError(f'{key}: expected {pairs} public pairs, got {n}')
        views[subset] = dict(pairs=n,successes=successes,pre=pre,ncm=ncm,sr=sr,rmse_px=rmse)
    for subset in ('clean','stress'):
        record = validation[subset]
        views[subset] = {k:record[k] for k in ('pairs','successes',*METRICS)}
    return views


def reference_intervals(a,b):
    """Paired percentile intervals after resampling the same reference directories."""
    import numpy as np
    if a.keys()!=b.keys():
        raise ValueError('Validation reference-directory IDs do not match')
    keys = sorted(a)
    diff = np.asarray([[a[k][m]-b[k][m] for m in METRICS] for k in keys])
    resample = np.random.default_rng(66).integers(len(keys),size=(2000,len(keys)))
    low,high = np.quantile(diff[resample].mean(axis=1),[.025,.975],axis=0)
    return {m:[float(lo),float(hi)] for m,lo,hi in zip(METRICS,low,high)}


def endpoint_comparison(public,selection,ref_public,ref_selection):
    from tools.v21_validation import paired_changes
    views = evaluation_sets(public,selection)
    refs = evaluation_sets(ref_public,ref_selection)
    for subset,row in views.items():
        ref = refs[subset]
        row.update(delta_pre_pp=100*(row['pre']-ref['pre']), delta_ncm=row['ncm']-ref['ncm'],
                   delta_sr_pp=100*(row['sr']-ref['sr']), delta_rmse_px=row['rmse_px']-ref['rmse_px'],
                   delta_successes=row['successes']-ref['successes'])
        row['all_four_better'] = (row['delta_pre_pp']>0 and row['delta_ncm']>0
                                  and row['delta_sr_pp']>0 and row['delta_rmse_px']<0)
    def night(record):
        return {k:v for k,v in record['diagnostics']['per_pair'].items() if 'day-night' in k}
    own,baseline = night(public),night(ref_public)
    if len(own)!=100 or len(baseline)!=100:
        raise ValueError('Expected the 100 paired day-night image records')
    transitions = {'day_night':paired_changes(own,baseline)}
    intervals = {}
    for condition in ('clean','stress'):
        a,b = selection[condition],ref_selection[condition]
        transitions[condition] = paired_changes(a['per_pair'],b['per_pair'])
        intervals[condition] = reference_intervals(a['per_reference'],b['per_reference'])
    return {'metrics':views,'paired_transitions':transitions,'dir_bootstrap_delta95':intervals}


def verify_calibration_manifests(cal, subset, selection, calibration_file):
    from tools.v21_validation import fingerprint
    if cal['subset_sha256'] != subset['selection_sha256']:
        raise ValueError('Physical batch pilots and production use different training pairs')
    if cal['validation_manifest_sha256'] != selection['sha256']:
        raise ValueError('Physical batch pilots and production use different selection pairs')
    expected = fingerprint({'pairs':selection['pairs'], 'stress':selection['stress']})
    actual = cal.get('validation_protocol_sha256')
    if actual is None:
        if calibration_file is None:
            raise ValueError('Supply the original --calibration file to verify its selection and stress protocol')
        pilot = read_yaml(Path(calibration_file).parent/'selection_manifest.yml')
        if pilot['training_sha256'] != cal['subset_sha256'] or fingerprint(pilot['pairs']) != cal['validation_manifest_sha256']:
            raise ValueError('Original pilot manifest and calibration receipt disagree')
        actual = fingerprint({'pairs':pilot['pairs'], 'stress':pilot['stress']})
    if actual != expected:
        raise ValueError('Physical batch pilots and production use different selection and stress protocols')
    return expected


def first_batch_signature(log, epoch):
    pattern = re.compile(rb'Epoch '+str(epoch).encode()+rb' first batch pairs and student pixels SHA256 ([0-9a-f]{64})')
    with log.open('rb') as stream:
        signatures = {match.group(1).decode() for line in stream for match in pattern.finditer(line)}
    if len(signatures) != 1:
        raise ValueError(f'Expected one distinct first-batch data signature for epoch {epoch} in {log}')
    return signatures.pop()


def prepare(root, gpu, paths_file, config, calibration_file):
    from tools.v21_validation import build_manifest
    path_snapshot = root/'paths.yml'
    paths = load_paths(path_snapshot if path_snapshot.exists() else paths_file)
    if not path_snapshot.exists():
        key = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        paths.update(train_pairs_manifest=str(root/'subset.yml'),
                     checkpoint_dir=str(Path(paths['checkpoint_dir'])/'v21'/key),
                     pretrain_resume_checkpoint=None, finetune_resume_checkpoint=None,
                     pretrain_init_checkpoint=None, finetune_init_checkpoint=None)
        write_yaml(path_snapshot, {'paths':paths})
    config_snapshot = root/'experiments.yml'
    if not config_snapshot.exists():
        write_yaml(config_snapshot,load_settings(config or paths.get('v21_experiments_config')))
    settings = read_yaml(config_snapshot)
    cal_path = root/'calibration.yml'
    if not cal_path.exists():
        if not calibration_file:
            raise ValueError('An initial run requires --calibration from the physical-card pilots')
        cal = read_yaml(calibration_file)
    else:
        cal = read_yaml(cal_path)
    ids = settings[f'gpu{gpu}']
    batches = dict(cal['batches'])
    if gpu == 1 and 'B10' not in batches:
        batches['B10'] = min(batches['B10_'+k] for k in ids['B10']['transfer_from'])
    if cal['gpu'] != gpu or not all(type(batches.get(i)) is int and
            settings['minimum_batch'] <= batches[i] <= 8 for i in ids):
        raise ValueError('Calibration must identify the chosen GPU and measured physical batches for all arms')
    subset = build_subset(paths['train_data_root'],settings['subset_seed'])
    if subset['selection_sha256'] != settings['subset_sha256']:
        raise ValueError('v21 train manifest does not match the v20 2,409-pair reference')
    saved = Path(paths['train_pairs_manifest'])
    if saved.exists() and read_yaml(saved) != subset:
        raise ValueError('The saved training manifest differs from the current dataset')
    write_yaml(saved,subset)
    selection = build_manifest(paths['train_data_root'],subset,root/'selection_manifest.yml')
    protocol = verify_calibration_manifests(cal,subset,selection,calibration_file)
    if not cal_path.exists() or cal.get('validation_protocol_sha256') != protocol:
        write_yaml(cal_path,{**cal,'validation_protocol_sha256':protocol})
    return V21Queue(root,gpu,paths,settings,batches)


class BatchChanged(Exception):
    """Rebuild matching controls and dependencies after a measured training memory limit."""


class V21Queue(Queue):
    def __init__(self,root,gpu,paths,settings,batches):
        super().__init__(root,gpu,paths,settings,[])
        self.batches = batches
        self.specs = settings[f'gpu{gpu}']
        self.base = 'A0' if gpu == 0 else 'B0'
        self.attempted = set()
        self.transfer = self.state.get('selection',{}).get('transfer')

    def stage_config(self,arm,stage,end):
        return training_config(self.settings,arm,self.root.name,stage,end)

    def check_paired_inputs(self,arm,epoch):
        name, batch = arm['name'], arm['batch']
        case = name.split('_')[0]
        reference = {'B1':'B0','B3':'B2','B4':'B0','B5':'B0','B6':'B0',
                     'B7':'B0','B9':'B8','B10':'B2'}.get(case)
        if reference is None:
            return
        ref = self.physical_name(reference,batch)
        own_hash = first_batch_signature(self.root/name/'pretrain.txt',epoch)
        info = dict(candidate=name,reference=ref,epoch=epoch,student_input_sha256=own_hash)
        ref_score = score_path(self.root,ref,'screen','pretrain',epoch)
        if ref_score.exists():
            ref_hash = first_batch_signature(self.root/ref/'pretrain.txt',epoch)
            own = read_json(score_path(self.root,name,'screen','pretrain',epoch))['epoch_losses']
            other = read_json(ref_score)['epoch_losses']
            info.update(reference_input_sha256=ref_hash, matching_inputs=own_hash==ref_hash,
                        epoch_match_loss=own['loss_match'], reference_match_loss=other['loss_match'],
                        delta_match_loss=own['loss_match']-other['loss_match'],
                        candidate_teacher_loss=own['loss_teacher'],reference_teacher_loss=other['loss_teacher'])
        else:
            info['status'] = 'paired reference epoch unavailable'
        atomic_json(self.root/name/'paired_inputs'/f'pretrain-e{epoch:03d}.json',info)
        if info.get('matching_inputs') is False:
            raise ValueError(f'{name} vs {ref}: first batch IDs or student images differ before teacher activation')
        if info.get('candidate_teacher_loss',0) != 0 or info.get('reference_teacher_loss',0) != 0:
            raise ValueError(f'{name} vs {ref}: unexpected pre-activation teacher contribution')

    def after_epoch(self,arm,tier,stage,epoch,checkpoint):
        if self.gpu == 1 and tier == 'screen' and stage == 'pretrain' and epoch <= self.settings['decision_schedule']['START_EPOCH']:
            self.check_paired_inputs(arm,epoch)
        if (stage,epoch) not in fixed_epochs(self.settings,tier):
            return
        from tools.v21_validation import score_selection
        dest = validation_path(self.root,arm['name'],tier,stage,epoch)
        manifest = self.root/'selection_manifest.yml'
        if dest.is_file():
            saved = read_json(dest)
            frozen = read_yaml(manifest)
            if (saved.get('checkpoint')==str(checkpoint) and
                saved.get('checkpoint_mtime_ns')==checkpoint.stat().st_mtime_ns and
                saved.get('manifest_sha256')==frozen['sha256'] and
                saved.get('protocol_sha256')==frozen['protocol_sha256'] and
                all(saved.get(k,{}).get('pairs')==135 for k in ('clean','stress'))):
                return
        dest.parent.mkdir(parents=True,exist_ok=True)
        score_selection(checkpoint,manifest,self.paths,self.gpu,dest)

    def report_case(self,case,batch,tier):
        name = self.physical_name(case,batch)
        def get_result(physical,stage,epoch):
            return (read_json(score_path(self.root,physical,tier,stage,epoch)),
                    read_json(validation_path(self.root,physical,tier,stage,epoch)))
        comparisons = []
        interactions = []
        for stage,epoch in fixed_epochs(self.settings,tier):
            own = get_result(name,stage,epoch)
            factors = {case:evaluation_sets(*own)}
            for reference in reference_ids(case,self.transfer) or [case]:
                ref = self.physical_name(reference,batch)
                other = get_result(ref,stage,epoch) if ref!=name else own
                factors[reference] = evaluation_sets(*other)
                comparisons.append(dict(candidate=case,physical=name,reference=ref,batch=batch,tier=tier,
                                        stage=stage,epoch=epoch,**endpoint_comparison(*own,*other)))
            # (A with teacher - A) - (RepVGG with same teacher - RepVGG); exposure is analogous.
            cells = {'B3':('B2','B1'), 'B9':('B8','B1'), 'B10':('B2',self.transfer)}.get(case)
            if cells and all(k in factors for k in (*cells,'B0')):
                direct,other_case = cells
                for subset,values in factors[case].items():
                    interaction = {m:values[m]-factors[direct][subset][m]-factors[other_case][subset][m]
                                     +factors['B0'][subset][m] for m in METRICS}
                    interactions.append(dict(candidate=case,effect=f'({case}-{direct})-({other_case}-B0)',
                                             batch=batch,tier=tier,stage=stage,epoch=epoch,subset=subset,
                                             **interaction))
        folder = self.root/'reports'
        atomic_json(folder/f'{name}_{tier}.json',{'comparisons':comparisons,'interactions':interactions})
        all_rows,all_interactions = [],[]
        for path in sorted(folder.glob('*.json')):
            record = read_json(path)
            all_interactions.extend(record['interactions'])
            for comparison in record['comparisons']:
                meta = {k:comparison[k] for k in ('candidate','physical','reference','batch','tier','stage','epoch')}
                for subset,row in comparison['metrics'].items():
                    all_rows.append({**meta,'subset':subset,**row})
        for filename,data in [('comparison.csv',all_rows),('interaction.csv',all_interactions)]:
            if data:
                target = self.root/filename
                tmp = target.with_suffix('.csv.tmp')
                with tmp.open('w',newline='',encoding='utf-8-sig') as f:
                    writer = csv.DictWriter(f,fieldnames=list(data[0]))
                    writer.writeheader()
                    writer.writerows(data)
                os.replace(tmp,target)

    def batch(self,case):
        cap = min(self.batches[case], self.state.get('memory_caps',{}).get(case,8))
        refs = reference_ids(case,self.transfer)
        return min([cap,*(self.batch(r) for r in refs)])

    def physical_name(self,case,batch=None):
        return arm_name(case, batch if batch is not None else self.batch(case), self.transfer)

    def execute(self,case,batch,tier):
        name = self.physical_name(case,batch)
        key = f'{name}/{tier}'
        if key in self.state['completed']:
            return True
        if key in self.attempted:
            return False
        self.attempted.add(key)
        self.state['active'] = key
        self.save()
        arm = make_arm(self.settings,case,batch,self.transfer)
        arm['name'] = name
        start = time.monotonic()
        # A retry can reuse finished epoch checkpoints if evaluation or publication was interrupted.
        for attempt in (1,2):
            try:
                parent = self.stage(arm,tier,'pretrain')
                self.stage(arm,tier,'finetune',parent)
                self.report_case(case,batch,tier)
            except TrainingMemoryLimit as exc:
                self.state['failures'][key] = str(exc)
                if batch <= self.settings['minimum_batch']:
                    self.log(f'{key}: failed at the minimum approved physical batch: {exc}')
                    self.save()
                    return False
                self.state.setdefault('memory_caps',{})[case] = batch-1
                self.state.setdefault('retired',{})[key] = self.state['failures'].pop(key)
                self.log(f'{key}: training memory limit; restarting at {batch-1} with matched references. {exc}')
                self.save()
                raise BatchChanged from exc
            except (OSError,RuntimeError,ValueError,KeyError,MemoryError,subprocess.CalledProcessError) as exc:
                self.state['failures'][key] = f'{type(exc).__name__}: {exc}'
                self.log(f'{key} attempt {attempt}: {self.state["failures"][key]}')
                self.save()
            else:
                self.state['failures'].pop(key,None)
                self.state['completed'][key] = {
                    'completed':time.time(), 'session_seconds':time.monotonic()-start,
                    'arm':case, 'batch':batch, 'transfer':self.transfer if case=='B10' else None}
                self.save()
                return True
        return False

    def ensure(self,case,tier,batch=None):
        """Run reference cells at this *same* batch, including for a late memory fallback."""
        if batch is None:
            batch = self.batch(case)
        key = f'{self.physical_name(case,batch)}/{tier}'
        missing = []
        if tier == 'deep' and not self.ensure(case,'screen',batch):
            missing.append(f'{self.physical_name(case,batch)}/screen')
        else:
            for reference in reference_ids(case,self.transfer):
                if not self.ensure(reference,tier,batch):
                    missing.append(f'{self.physical_name(reference,batch)}/{tier}')
        blocked = self.state.setdefault('blocked',{})
        if missing:
            if blocked.get(key) != missing:
                blocked[key] = missing
                self.log(f'{key} awaits matched controls: {", ".join(missing)}')
                self.save()
            return False
        if key in blocked:
            del blocked[key]
            self.save()
        return self.execute(case,batch,tier)

    def choices(self,cases):
        values = {}
        for case in cases:
            batch = self.batch(case)
            name = self.physical_name(case,batch)
            control = self.physical_name(self.base,batch)
            if all(f'{n}/screen' in self.state['completed'] for n in (name,control)):
                values[case] = selection_deltas(self.root,self.settings,name,control)
        order = rank_validation(values,self.settings['ranking'])
        return order,values

    def run_plan(self):
        self.state['blocked'] = {}
        for case in self.specs:
            if case != 'B10':
                self.ensure(case,'screen')
        selection = {'validation':'135 held-out BIT pairs; equal reference-directory weight',
                     'ranking_metrics':self.settings['ranking']}
        optional = None
        if self.gpu==0:
            arches,arch_rows = self.choices(['A7','A8','A9'])
            ablations,ablation_rows = self.choices(['A3','A4','A5','A6'])
            selected = ['A0','A1','A2',*arches[:2],*ablations[:1]]
            selection.update(scores={**arch_rows,**ablation_rows}, architecture_order=arches,
                             ablation_order=ablations)
            optional = next(iter(arches[2:]),None)
        else:
            order,rows = self.choices(self.specs['B10']['transfer_from'])
            eligible = [case for case in order if rows[case]['eligible']]
            # If every mechanism misses the preregistered gate, B4 is the fixed exploratory transfer.
            self.transfer = eligible[0] if eligible else ('B4' if 'B4' in rows else next(iter(order),None))
            selection.update(transfer=self.transfer,scores=rows,mechanism_order=order,
                             exploratory_transfer=not bool(eligible))
            self.state['selection'] = selection
            self.save()
            selected = ['B0','B1','B2','B3']
            if self.transfer:
                self.ensure('B10','screen')
                selected += [self.transfer,'B10']
        selection['long_arms'] = selected
        self.state['selection'] = selection
        self.save()
        self.log(f'BIT validation selection: {selected}, transfer={self.transfer}')
        for case in selected:
            self.ensure(case,'deep')
        if optional and not self.state['failures'] and not self.state['blocked']:
            estimate = self.estimate_extension(optional)
            remaining = self.settings['target_hours']*3600 - (time.time()-self.state['started'])
            selection['optional'] = {'arm':optional, 'estimated_seconds':estimate,
                                     'remaining_seconds':remaining}
            optional_key = self.physical_name(optional)+'/deep'
            # Once started, an optional extension is finished on the next invocation as well.
            if optional_key in self.state.get('optional_started',[]) or estimate < remaining:
                self.state['optional_started'] = [optional_key]
                self.save()
                self.ensure(optional,'deep')
        self.save()

    def estimate_extension(self,case):
        batch = self.batch(case)
        cases = [case,*reference_ids(case,self.transfer)]
        seconds = 0
        for current in cases:
            name = self.physical_name(current,batch)
            if name+'/deep' in self.state['completed']:
                continue
            for stage in ('pretrain','finetune'):
                short = self.settings['screen'][stage]
                extra = self.settings['deep'][stage] - (short if stage=='pretrain' else 0)
                totals = []
                for epoch in range(1,short+1):
                    rec = read_json(score_path(self.root,name,'screen',stage,epoch))
                    totals.append(rec.get('training_seconds',0)+rec['evaluation_seconds'])
                seconds += extra*sum(totals)/len(totals)
        return seconds*self.settings['optional_time_margin']

    def run(self):
        self.state['status'] = 'running'
        self.save()
        self.log(f'Starting v21 GPU {self.gpu}: {", ".join(self.specs)}; BIT selection, 890-pair epoch reports.')
        while True:
            try:
                self.run_plan()
                break
            except BatchChanged:
                continue
        self.state['active'] = None
        incomplete = bool(self.state['failures'] or self.state['blocked'])
        self.state['status'] = 'incomplete' if incomplete else 'complete'
        self.save()
        self.log(f'{self.state["status"]}: {len(self.state["completed"])} jobs; '
                 f'failures {self.state["failures"]}; blocked {self.state["blocked"]}')
        if incomplete:
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,choices=(0,1),required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--paths',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--calibration',type=Path,help='validated physical batch and pilot settings for this GPU')
    args = parser.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with run_lock(root/'.queue.lock'):
        prepare(root,args.gpu,args.paths,args.config,args.calibration).run()


if __name__=='__main__':
    main()
