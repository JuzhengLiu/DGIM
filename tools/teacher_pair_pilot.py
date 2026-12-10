"""Paired, seed-66 RepVGG pilot for two frozen DINOv3 teachers on BIT."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
import random
import sys
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from filelock import FileLock
from src.config.paths import load_paths
from tools.run_v22 import FullQueue, freeze, freeze_training_paths, isolated_paths, load_settings, manifest, training_targets
from tools.score_training_epochs import atomic_json
from tools.teacher_sweep import read_yaml, run_lock


TEACHERS = {
    'convnext_large': 'dinov3_convnext_large_pretrain_lvd1689m',
    'vith16plus': 'dinov3_vith16plus_pretrain_lvd1689m',
}


def pilot_manifest(targets, count, seed):
    """Distribute the exact pair budget proportionally across scene/modality strata."""
    if not 1 <= count <= len(targets):
        raise ValueError(f'--pairs must be between 1 and {len(targets)}')
    groups = defaultdict(list)
    for target in sorted(targets):
        groups[Path(target).parts[:2]].append(target)
    shares = {g: len(rows) * count // len(targets) for g, rows in groups.items()}
    extra = count - sum(shares.values())
    priorities = sorted(groups, key=lambda g: (-(len(groups[g]) * count % len(targets)), g))
    for group in priorities[:extra]:
        shares[group] += 1
    rng = random.Random(seed)
    selected = sorted(t for g in sorted(groups) for t in rng.sample(groups[g], shares[g]))
    return {**manifest(selected), 'available': len(targets), 'seed': seed}


def publish_paired(root):
    """Publish same-epoch comparisons and distinguish paired endpoints from partial runs."""
    with FileLock(str(root / '.comparison.lock')):
        by_epoch = defaultdict(dict)
        for name in TEACHERS:
            for path in sorted((root / name / name / 'metrics').glob('*.json')):
                rec = json.loads(path.read_text(encoding='utf-8'))
                if 'epoch_losses' not in rec:
                    continue
                losses = rec['epoch_losses']
                row = dict(rec['metrics'], loss_match=losses['loss_match'],
                           loss_teacher=losses['loss_teacher'], rank_fraction=losses.get('guide/rank_fraction'),
                           rank_constraints=losses.get('guide/rank_constraints'), checkpoint=rec['checkpoint'])
                by_epoch[rec['stage'], rec['epoch']][name] = row
        rows = []
        for stage, epoch in sorted(by_epoch, key=lambda x: (x[0] != 'pretrain', x[1])):
            both = by_epoch[stage, epoch]
            row = dict(stage=stage, epoch=epoch, **both)
            if set(both) == set(TEACHERS):
                a, b = both['vith16plus'], both['convnext_large']
                fields = ('pre', 'ncm', 'successes', 'sr', 'rmse_px')
                row['vit_minus_convnext'] = {k: a[k] - b[k] for k in fields}
                if stage == 'pretrain' and epoch <= 2 and any(a[k] != b[k] for k in (*fields, 'loss_match')):
                    raise RuntimeError(f'Before teacher activation the two runs disagree at P{epoch}')
            rows.append(row)
        atomic_json(root / 'comparison.json', rows)


class PilotQueue(FullQueue):
    def after_epoch(self, arm, tier, stage, epoch, checkpoint):
        publish_paired(self.root.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--paths', type=Path, help='Machine-specific path overrides.')
    parser.add_argument('--test-zip', type=Path, help='Full released 890-pair archive; overrides ablation_test_zip.')
    parser.add_argument('--pairs', type=int, default=128)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--finetune', type=int, default=2, help='Epochs from each P8, 0 for pretraining only.')
    parser.add_argument('--gpu', type=int, default=0, choices=(0, 1))
    parser.add_argument('--arm', choices=('both', *TEACHERS), default='both')
    parser.add_argument('--vit-cache', type=Path, help='Default: RUN_DIR/vith16plus_cache.')
    parser.add_argument('--prepare-only', action='store_true', help='Write the training subset for offline extraction.')
    args = parser.parse_args()
    if args.batch <= 0 or args.pairs % args.batch or args.finetune < 0:
        parser.error('Use a positive batch that divides the pilot pair count, and a nonnegative finetune duration.')
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = load_paths(args.paths)
    if args.test_zip:
        paths['ablation_test_zip'] = str(args.test_zip.resolve())
    settings = load_settings(paths, REPO / 'configs' / 'v24_full.yml')
    settings['full'] = dict(pretrain=8, finetune=args.finetune)
    settings['arms'] = {name: dict(backbone='RepVGG', teacher=True) for name in TEACHERS}
    subset = pilot_manifest(training_targets(paths['train_data_root']), args.pairs, settings['seed'])
    if not args.prepare_only:
        with ZipFile(paths['ablation_test_zip']) as archive:
            pairs = [PurePosixPath(n) for n in archive.namelist() if n.lower().endswith('.npy')]
            groups = Counter(p.parts[-4:-2] for p in pairs)
            if len(set(pairs)) != 890 or sorted(groups.values()) != [30, 30, 60, 80, 90] + [100] * 6:
                raise ValueError('--test-zip must point to the complete 290 + 600 release used by DGIM scoring.')
    with FileLock(str(root / '.protocol.lock')):
        freeze(root / 'train.yml', subset)
        if not args.prepare_only:
            freeze(root / 'protocol.yml', dict(batch=args.batch, train_root=paths['train_data_root'],
                   train_sha256=subset['selection_sha256'], test_zip=paths['ablation_test_zip'], settings=settings))
    print(f"Training manifest: {root / 'train.yml'} ({subset['selected']} pairs, SHA256 {subset['selection_sha256']})", flush=True)
    if args.prepare_only:
        return
    caches = dict(convnext_large=Path(paths['teacher_cache_dir']),
                  vith16plus=(args.vit_cache or root / 'vith16plus_cache').resolve())
    names = list(TEACHERS) if args.arm == 'both' else [args.arm]
    for name in names:
        identity = read_yaml(caches[name] / 'manifest.yml')
        if not identity['complete'] or identity['model'] != TEACHERS[name]:
            raise ValueError(f'{caches[name]} must contain a complete {TEACHERS[name]} cache.')
        if name == 'vith16plus' and identity['selection_sha256'] != subset['selection_sha256']:
            raise ValueError('ViT cache was prepared for a different training subset.')
    for name in names:
        lane = root / name
        lane.mkdir(exist_ok=True)
        with run_lock(lane / '.queue.lock'):
            local = isolated_paths(paths, root, root / 'checkpoints')
            local['teacher_cache_dir'] = str(caches[name])
            freeze_training_paths(lane / 'paths.yml', local)
            freeze(lane / 'device.yml', {'gpu': args.gpu})
            queue = PilotQueue(lane, args.gpu, local, settings, [])
            # Replicate the full-data training/epoch hand-over, including deterministic resume and scoring.
            arm = dict(name=name, batch=args.batch, backbone='RepVGG', teacher={'ENABLED': True, **settings['teacher']})
            parent = queue.stage(arm, 'full', 'pretrain')
            if args.finetune:
                queue.stage(arm, 'full', 'finetune', parent)


if __name__ == '__main__':
    main()
