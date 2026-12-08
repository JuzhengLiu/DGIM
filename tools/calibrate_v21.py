"""Calibrate the advertised physical batches using real DGIM updates in both stages."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from src.config.paths import load_paths
from tools.board_budget import run_limited
from tools.paired_experiments import training_memory_error
from tools.run_v21 import load_settings, make_arm, training_config, reference_ids
from tools.score_training_epochs import atomic_json, query_card
from tools.teacher_sweep import build_subset, read_yaml, run_lock, write_yaml
from tools.v21_validation import build_manifest


def matched_batches(specs, minimum_batch, run_case):
    """Choose the highest measured batch shared by each arm and its comparison controls."""
    @lru_cache(maxsize=None)
    def passes(case, batch, transfer):
        for control in reference_ids(case, transfer):
            if not passes(control, batch, None):
                return False
        return run_case(case, batch, transfer)['ok']

    batches = {}
    for case, spec in specs.items():
        transfers = spec.get('transfer_from', [None])
        for batch in range(8, minimum_batch - 1, -1):
            if all(passes(case, batch, transfer) for transfer in transfers):
                batches[case] = batch
                break
        else:
            raise RuntimeError(f'{case} and its controls have no common measured batch ≥ {minimum_batch}')
    return batches


def calibrate(args):
    from tools.pilot_signals import read_pilot_signals

    dest=args.run_dir.resolve()
    paths=load_paths(args.paths)
    settings=load_settings(args.config or paths.get('v21_experiments_config'))
    subset=build_subset(paths['train_data_root'],settings['subset_seed'])
    if subset['selection_sha256'] != settings['subset_sha256']:
        raise ValueError('Calibration and production training manifests disagree')
    manifest=dest/'selection_manifest.yml'
    frozen = build_manifest(paths['train_data_root'],subset,manifest)
    pool=list(subset['targets'])
    random.Random(66).shuffle(pool)
    gpu=args.gpu
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=query_card('--query-gpu=uuid',gpu))
    limit=settings['board_limit_gb']
    def run_case(case,batch,transfer=None):
        key=f'{case}_{transfer}_b{batch}' if transfer else f'{case}_b{batch}'
        receipt,log=dest/(key+'.json'),dest/(key+'.txt')
        arm=make_arm(settings,case,batch,transfer)
        signature = {'arm':arm,'settings':settings,'subset':settings['subset_sha256'],
                     'device':env['CUDA_VISIBLE_DEVICES'],'steps':args.steps,
                     'repvgg_pilot_init':str(args.repvgg_pilot_init),'inception_pilot_init':str(args.inception_pilot_init)}
        digest=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            if digest!=rec['settings_sha256']:raise ValueError(f'Pilot config changed for {key}; use a new directory')
            if rec.get('validation_protocol_sha256', frozen['protocol_sha256']) != frozen['protocol_sha256']:
                raise ValueError(f'Pilot validation protocol changed for {key}')
            return rec
        print('PILOT',key,flush=True)
        record={'case':case,'batch':batch,'transfer':transfer,'settings_sha256':digest,
                'validation_protocol_sha256':frozen['protocol_sha256']}
        with tempfile.TemporaryDirectory(prefix=key+'-',dir=dest) as temp:
            t=Path(temp)
            small=dict(paths,train_pairs_manifest=str(t/'pairs.yml'),checkpoint_dir=str(t/'weights'),log_dir=str(t/'logs'),
                       pretrain_resume_checkpoint=None,finetune_resume_checkpoint=None,pretrain_init_checkpoint=None,finetune_init_checkpoint=None)
            write_yaml(t/'paths.yml',{'paths':small})
            write_yaml(t/'pairs.yml',{'targets':pool[:batch*args.steps]})
            init=None
            if gpu==1:init=args.inception_pilot_init if arm['backbone']=='InceptionNeXt' else args.repvgg_pilot_init
            with log.open('w') as stream:
                for stage in ('pretrain','finetune'):
                    cfg=training_config(settings,arm,key,stage,settings['deep'][stage])
                    if cfg['TEACHER']['ENABLED']:
                        cfg['TEACHER'].update(START_EPOCH=0,RAMP_EPOCHS=1,STOP_EPOCH=2)
                    write_yaml(t/'stage.yml',cfg)
                    command=[sys.executable,'-u','train.py','--config',t/'stage.yml','--paths',t/'paths.yml','--stage',stage,
                             '--stop-after-epoch','1','--fresh','--board-limit-gb',str(limit),'--gpu-headroom-gb','3']
                    if init:command+=['--pretrained',init]
                    try:
                        peak=run_limited(command,REPO,env,stream,gpu,limit)
                    except (RuntimeError,subprocess.CalledProcessError) as exc:
                        stream.flush()
                        if not training_memory_error(exc,log,0):raise
                        record.update(ok=False,reason='memory',failed_stage=stage)
                        break
                    record[stage+'_GB']=round(peak,3)
                    teacher=cfg['TEACHER']
                    mode=teacher.get('MODE') if teacher['ENABLED'] else None
                    signals=read_pilot_signals(t/'logs'/case/stage/key,mode)
                    record[stage+'_signals']=signals
                    checks={'decision_rank_protect':'protected_pairs','decision_rank_sham':'protected_pairs',
                            'decision_rank_grid':'occupied_tiles','decision_rank_rescue':'rescue_points'}
                    if mode in checks and signals.get('guide/'+checks[mode],0)<=0:
                        raise ValueError(f'{key} missing real {checks[mode]}: {signals}')
                    if cfg['DATASET']['EXPOSURE_PROBABILITY'] and signals.get('guide/exposure_fraction',0)<=0:
                        raise ValueError(f'{key} has no exposed training views')
                    if peak>28.35:
                        record.update(ok=False,reason='screening_margin',failed_stage=stage)
                        break
                    init,=(t/'weights'/case/stage/key).glob('epoch=*.ckpt')
                    command=[sys.executable,'tools/v21_validation.py','--checkpoint',init,'--manifest',manifest,
                             '--root',paths['train_data_root'],'--output',t/'valid.json','--limit','12']
                    run_limited(command,REPO,env,stream,gpu,limit)
                    valid=json.loads((t/'valid.json').read_text())
                    record[stage+'_validation']={k:{n:valid[k][n] for n in ('pairs','successes','pre','ncm','sr','rmse_px')}
                                                  for k in ('clean','stress')}
                else:record['ok']=True
        atomic_json(receipt,record)
        print('MEASURED',key,record['ok'],record.get('pretrain_GB'),record.get('finetune_GB'),record.get('reason',''),flush=True)
        return record
    batches = matched_batches(settings[f'gpu{gpu}'], settings['minimum_batch'], run_case)
    write_yaml(dest/'calibration.yml',{'gpu':gpu,'batches':batches,'steps_each_stage':args.steps,
               'subset_sha256':subset['selection_sha256'],'validation_manifest_sha256':frozen['sha256'],
               'validation_protocol_sha256':frozen['protocol_sha256'],
               'board_guard_GB':limit,'screening_margin_GB':28.35})
    print('CALIBRATION COMPLETE',batches,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int,choices=(0,1),required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--paths',type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--steps',type=int,default=8)
    p.add_argument('--repvgg-pilot-init',type=Path)
    p.add_argument('--inception-pilot-init',type=Path)
    args=p.parse_args()
    args.run_dir.mkdir(parents=True,exist_ok=True)
    with run_lock(args.run_dir/'.lock'):calibrate(args)
