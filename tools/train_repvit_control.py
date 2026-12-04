"""Train full-data teacher-free RepViT and score every checkpoint on physical GPU 1."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

from filelock import FileLock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from tools.epoch_workbook import publish_epoch_workbook
from tools.score_training_epochs import archive_digest, query_card, score_one
from tools.teacher_sweep import archives, read_yaml, write_yaml

GPU = 1
ARM = 'repvit_no_teacher_full'


def log(root, message):
    line = f'{datetime.now().isoformat(timespec="seconds")} {message}'
    print(line, flush=True)
    with (root / 'run.txt').open('a', encoding='utf-8') as stream:
        print(line, file=stream)


def stage_config(settings, stage, run_name):
    trainer = {**settings['TRAINER'], **settings[stage], 'STAGE': stage,
               'EXP_NAME': ARM, 'RUN_NAME': run_name, 'SAVE_EVERY_N_EPOCHS': 1,
               'SAVE_LAST': False, 'EARLY_STOP_ENABLED': False}
    return {'DGIM': {'BACKBONE_TYPE': 'RepViT'}, 'DATASET': {'MGDPT_IMG_RESIZE': 512},
            'TRAINER': trainer, 'TEACHER': {**settings['TEACHER'], 'ENABLED': False, 'WEIGHT': 0.0}}


def run_stage(root, paths, stage, config, env, test_hash, pretrained=None):
    cfgpath = root / (stage + '.yml')
    if cfgpath.exists() and read_yaml(cfgpath) != config:
        raise ValueError(f'Stage settings differ from the archived configuration: {cfgpath}')
    write_yaml(cfgpath, config)
    folder = Path(paths['checkpoint_dir']) / ARM / stage / root.name
    available = archives(folder)
    for epoch in range(1, config['TRAINER']['MAX_EPOCHS'] + 1):
        if epoch not in available:
            args = [sys.executable, '-u', 'train.py', '--stage', stage, '--config', str(cfgpath),
                    '--paths', str(root / 'paths.yml'), '--gpu-headroom-gb', '3',
                    '--stop-after-epoch', str(epoch)]
            if epoch > 1:
                args.extend(['--resume', str(available[epoch - 1])])
            else:
                args.append('--fresh')
                if pretrained is not None:
                    args.extend(['--pretrained', str(pretrained)])
            log(root, f'{stage} epoch {epoch}: training on GPU {GPU}')
            with (root / (stage + '.txt')).open('ab') as stream:
                subprocess.run(args, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
            available = archives(folder)
        checkpoint = available[epoch]
        score_path = root / 'scores' / stage / f'epoch-{epoch:03d}.json'
        log(root, f'{stage} epoch {epoch}: evaluating {checkpoint.name} on GPU {GPU}')
        result = score_one(checkpoint, paths['ablation_test_zip'], score_path, test_hash, gpu=GPU)
        publish_epoch_workbook(root, required=score_path)
        metrics = result['metrics']
        log(root, f"{stage} epoch {epoch}: {metrics['pairs']} pairs, Pre={metrics['pre']:.3%}, "
                  f"NCM={metrics['ncm']:.2f}, SR={metrics['sr']:.3%}, RMSE={metrics['rmse_px']:.3f}")
    return available[config['TRAINER']['MAX_EPOCHS']]


def run(root, paths_config=None):
    resources = root / 'paths.yml'
    if resources.exists():
        paths = load_paths(resources)
    else:
        paths = load_paths(paths_config)
        run_key = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        paths.update(train_pairs_manifest=None, pretrain_init_checkpoint=None,
                     pretrain_resume_checkpoint=None, finetune_init_checkpoint=None,
                     finetune_resume_checkpoint=None,
                     checkpoint_dir=str(Path(paths['checkpoint_dir']) / 'repvit_controls' / run_key))
        write_yaml(resources, {'paths': paths})
    settings_file = root / 'control.yml'
    if not settings_file.exists():
        write_yaml(settings_file, read_yaml(paths['repvit_control_config']))
    settings = read_yaml(settings_file)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=query_card('--query-gpu=uuid', GPU),
               CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONUNBUFFERED='1')
    test_hash = archive_digest(Path(paths['ablation_test_zip']))
    pretrained = None
    for stage in ('pretrain', 'finetune'):
        cfg = stage_config(settings, stage, root.name)
        pretrained = run_stage(root, paths, stage, cfg, env, test_hash, pretrained)
    log(root, 'Completed both stages and all epoch evaluations')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, required=True, help='unique output directory; reuse it to continue')
    cli.add_argument('--paths', type=Path, help='machine-specific paths on first start')
    args = cli.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / '.repvit.lock'), timeout=0):
        run(root, args.paths)


if __name__ == '__main__':
    main()
