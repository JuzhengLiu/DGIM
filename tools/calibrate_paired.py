"""Calibrate physical batches and guidance strengths on BIT before a paired queue."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from src.datasets.bit_pairs import enumerate_training_pairs
from tools.board_budget import run_limited
from tools.paired_experiments import load_experiment_settings, make_arm_config, make_arm_spec
from tools.pilot_signals import read_pilot_signals
from tools.score_training_epochs import atomic_json
from tools.teacher_sweep import build_subset, query_gpu, read_yaml, run_lock, write_yaml


def validation(checkpoint, rows, output):
    import cv2
    import numpy as np
    import torch
    from src.datasets.preprocessing import read_clean_gray
    from src.utils.checkpoint import load_matcher
    from tools.score_repvgg_ablation import pair_metrics, summarize

    cv2.setNumThreads(1)
    model = load_matcher(checkpoint, device='cuda:0', half=True)
    values = []
    with torch.inference_mode():
        for pair in rows:
            batch = {}
            for i in (0, 1):
                image, mask, scale = read_clean_gray(pair[f'image{i}_path'], 512, 8, True)
                batch[f'image{i}'] = image[None].cuda().half()
                batch[f'scale{i}'] = scale[None].cuda()
                batch[f'mask{i}'] = mask[None, ::8, ::8].cuda()
            model(batch)
            arrays = [batch[k].float().cpu().numpy() for k in ('mkpts0_f', 'mkpts1_f', 'mconf_f')]
            values.append(pair_metrics(*arrays, np.loadtxt(pair['affine_matrix_path'])))
    atomic_json(output, dict(zip(('pairs','pre','ncm','successes','sr','rmse_px'), summarize(values))))


def pilot(args):
    gpu, folder = args.gpu, args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    paths = load_paths(args.paths)
    cfg = load_experiment_settings(args.config or paths['paired_experiments_config'])
    previous = read_yaml(args.guidance_calibration) if args.guidance_calibration else None
    if previous is not None:
        if gpu != 1 or previous['gpu'] != 1 or cfg.get('fixed_physical_batch', 0) < 1:
            raise ValueError('Fixed-batch guidance calibration requires GPU 1 and fixed_physical_batch in the settings')
        if previous['subset_sha256'] != cfg['subset_sha256']:
            raise ValueError('Previous guidance strengths belong to another training subset')
    subset = build_subset(paths['train_data_root'], cfg['subset_seed'])
    if subset['selection_sha256'] != cfg['subset_sha256']:
        raise ValueError('Pilot and production must use the same BIT manifest')
    signature = dict(gpu=gpu, settings=cfg, dataset=paths['train_data_root'], subset=cfg['subset_sha256'],
                     initializer=str(args.pilot_initializer), board=query_gpu(gpu,'uuid'),
                     calibration_code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     reused_guidance=previous)
    identity = folder/'pilot-settings.yml'
    if identity.exists() and read_yaml(identity)!=signature:
        raise ValueError('Different pilot settings: choose a new calibration directory')
    write_yaml(identity,signature)
    pool = list(subset['targets'])
    random.Random(66).shuffle(pool)
    chosen = set(pool)
    outside = [p for p in enumerate_training_pairs(paths['train_data_root'])
               if Path(p['image1_path']).relative_to(paths['train_data_root']).as_posix() not in chosen]
    random.Random(966).shuffle(outside)
    validation_file = folder/'pilot-validation.json'
    atomic_json(validation_file, outside[:32])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=query_gpu(gpu,'uuid'), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONUNBUFFERED='1')
    limit = cfg['board_limit_gb']
    def run_case(name, batch, weight=None, shuffled=False):
        key = f'{name}_b{batch}' + (f'_w{weight}' if weight else '') + ('_shuffled' if shuffled else '')
        output = folder/(key+'.json')
        if output.exists():
            return json.loads(output.read_text())
        log = folder/(key+'.txt')
        record = {'arm':name, 'batch':batch, 'weight':weight, 'shuffled':shuffled}
        start = time.monotonic()
        print('PILOT', key, flush=True)
        # Isolated pilot checkpoints are discarded; only measurements and configuration survive.
        with tempfile.TemporaryDirectory(prefix='case-',dir=folder) as tmp:
            t=Path(tmp)
            steps=12 if gpu==1 and not name.startswith('control') else 8
            write_yaml(t/'pairs.yml',{'targets':pool[:steps*batch]})
            local=dict(paths,train_pairs_manifest=str(t/'pairs.yml'),log_dir=str(t/'logs'),
                       checkpoint_dir=str(t/'weights'),pretrain_init_checkpoint=None,finetune_init_checkpoint=None,
                       pretrain_resume_checkpoint=None,finetune_resume_checkpoint=None)
            write_yaml(t/'paths.yml',{'paths':local})
            over={'START_EPOCH':0,'RAMP_EPOCHS':1,'STOP_EPOCH':2,'SHUFFLE':shuffled}
            if weight is not None:over['WEIGHT']=weight
            arm=make_arm_spec(cfg,gpu,name,batch,over)
            init=args.pilot_initializer if arm['backbone']=='RepVGG' else None
            with log.open('w',encoding='utf8') as stream:
                for stage in ('pretrain','finetune'):
                    config=make_arm_config(cfg,arm,key,stage,cfg['deep'][stage])
                    write_yaml(t/'stage.yml',config)
                    cmd=[sys.executable,'-u','train.py','--config',t/'stage.yml','--paths',t/'paths.yml',
                         '--stage',stage,'--stop-after-epoch','1','--fresh','--board-limit-gb',str(limit)]
                    if init:cmd+=['--pretrained',init]
                    try:
                        peak=run_limited(cmd,REPO,env,stream,gpu,limit)
                    except (RuntimeError,subprocess.CalledProcessError) as exc:
                        stream.flush()
                        message=log.read_text(errors='replace')[-8000:]
                        if 'out of memory' not in message.lower() and 'board budget:' not in str(exc):
                            raise RuntimeError(f'{key} {stage}: {message[-2600:]}') from exc
                        record.update(ok=False,reason='memory',failed_stage=stage)
                        break
                    record[stage+'_GB']=round(peak,3)
                    mode = config['TEACHER'].get('MODE') if config['TEACHER']['ENABLED'] else None
                    record[stage+'_signals']=read_pilot_signals(t/'logs'/name/stage/key,mode)
                    archives=list((t/'weights'/name/stage/key).glob('epoch=*.ckpt'))
                    if len(archives)!=1:raise RuntimeError(f'{key} {stage} did not save one checkpoint')
                    init=archives[0]
                    if stage=='pretrain' and gpu==1 and not name.startswith('control'):
                        # Compare strengths on training-domain held-out pairs, never the 890-pair test.
                        subprocess.run([sys.executable,__file__,'--score',init,validation_file,t/'valid.json'],
                                       env=env,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT,check=True)
                        record['validation_pretrain']=json.loads((t/'valid.json').read_text())
                    if peak>28.35:
                        record.update(ok=False,reason='calibration margin',failed_stage=stage)
                        break
                else:
                    subprocess.run([sys.executable,__file__,'--score',init,validation_file,t/'valid.json'],
                                   env=env,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT,check=True)
                    record['validation_finetune']=json.loads((t/'valid.json').read_text())
                    if name.startswith('control') and not (folder/'full-test.json').exists():
                        from tools.score_training_epochs import score_one
                        from tools.epoch_workbook import publish_epoch_workbook
                        from tools.paired_experiments import epoch_losses
                        full=folder/'full-test'/name/'metrics'/'finetune-e001.json'
                        result=score_one(init,paths['ablation_test_zip'],full,gpu=gpu,diagnostics=True)
                        result['epoch_losses']=epoch_losses(result)
                        atomic_json(full,result)
                        publish_epoch_workbook(folder/'full-test',required=full)
                        atomic_json(folder/'full-test.json',result['metrics'])
                    record['ok']=True
        record['seconds']=round(time.monotonic()-start,1)
        atomic_json(output,record)
        print('MEASURED',key,json.dumps(record),flush=True)
        return record

    def largest(name,start,weight=None):
        for batch in range(start,0,-1):
            if run_case(name,batch,weight)['ok']:return batch
        raise RuntimeError(f'{name} did not fit at one pair')

    # Existing two-card batch-8 measurements exceed 29 decimal GB on this server.
    batches,overrides={},{}
    if previous is not None:
        batch=cfg['fixed_physical_batch']
        def require_case(*values):
            result=run_case(*values)
            if not result['ok']:
                raise RuntimeError(f"Physical batch {batch} failed calibration for {result['arm']}: {result['reason']}")
        require_case(f'control_b{batch}',batch)
        for name in cfg['guidance_finalists']:
            weight=previous['teacher_overrides'][name]['WEIGHT']
            require_case(name,batch,weight)
            require_case(name,batch,weight,True)
            batches[name]=batch
            overrides[name]={'WEIGHT':weight}
        require_case('student_only',batch,overrides['hard_negative']['WEIGHT'])
        batches['student_only']=batch
    else:
        base_batch=largest('control_b7',7)
    if gpu==0:
        for name in cfg['backbones']:
            if name not in ('repvit30','repvit14'):
                batches[name]=largest(name,base_batch)
        # The depth-only comparison must run both physical batches identically.
        for batch in range(base_batch,0,-1):
            if run_case('repvit30',batch)['ok'] and run_case('repvit14',batch)['ok']:
                batches.update(repvit30=batch,repvit14=batch)
                break
        else:raise RuntimeError('No common RepViT batch fits')
    elif previous is None:
        for name in cfg['guidance_finalists']:
            weight=cfg['guidance'][name]['WEIGHT']
            for batch in range(base_batch,0,-1):
                first=run_case(name,batch,weight)
                if not first['ok']:continue
                second=run_case(name,batch,weight/2)
                if not second['ok']:continue
                # Compare two coefficients at one batch, with identical train and holdout pairs.
                best=max([first,second],key=lambda r:(r['validation_pretrain']['pre'],
                            r['validation_pretrain']['ncm'],-r['weight']))
                if not run_case(name,batch,best['weight'],True)['ok']:continue
                if name=='hard_negative':
                    if not run_case('student_only',batch,best['weight'])['ok']:continue
                    batches['student_only']=batch
                batches[name]=batch
                overrides[name]={'WEIGHT':best['weight']}
                break
            else:raise RuntimeError(f'No common batch fits {name} and its controls')
    for batch in sorted(set(batches.values())):
        if not run_case(f'control_b{batch}',batch)['ok']:raise RuntimeError(f'Control at batch {batch} failed')
    result={'gpu':gpu,'batches':batches,'teacher_overrides':overrides,'subset_sha256':subset['selection_sha256'],
            'pilot_initializer':str(args.pilot_initializer) if args.pilot_initializer else None,
            'validation_pairs':32,'board_guard_GB':limit,'screening_margin_GB':28.35}
    write_yaml(folder/'calibration.yml',result)
    print('CALIBRATION COMPLETE',result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpu',type=int,choices=(0,1))
    cli.add_argument('--run-dir',type=Path)
    cli.add_argument('--paths',type=Path)
    cli.add_argument('--config', type=Path, help='paired experiment settings for calibration')
    cli.add_argument('--guidance-calibration', type=Path, help='reuse measured teacher strengths and test the configured fixed physical batch')
    cli.add_argument('--pilot-initializer',type=Path,help='optional trained RepVGG for pilot sensitivity only')
    cli.add_argument('--score',nargs=3,type=Path,metavar=('WEIGHT','PAIRS','OUTPUT'))
    args=cli.parse_args()
    if args.score:
        validation(args.score[0],json.loads(args.score[1].read_text()),args.score[2])
    else:
        if args.run_dir is None or args.gpu is None:cli.error('--run-dir and --gpu required')
        args.run_dir.mkdir(parents=True,exist_ok=True)
        with run_lock(args.run_dir/'.calibration.lock'):
            pilot(args)
