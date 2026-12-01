"""Prepare a scene-disjoint BIT smoke test and score raw matches in original pixels.

Launch from the DGIM repository with PYTHONPATH set to the current directory.
The test artifacts live in
a separate directory and all paths in split.csv are relative to the split root.
"""

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import random
import re
import shutil

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.config.paths import REPO_ROOT, load_paths
from src.config.training import load_stage_config
from src.datasets.preprocessing import enumerate_training_pairs, read_clean_gray
from src.utils.checkpoint import load_matcher


SEED = 66
PAIR_FIELDS = ('split', 'scene', 'image0', 'image1', 'homography')
PROFILES = {
    'smoke': {'batch': 1, 'pretrain': 2, 'finetune': 1},
    'pilot': {'batch': 2, 'pretrain': 6, 'finetune': 2},
}


def prepare(out, paths_file, profile):
    paths = load_paths(paths_file)
    data_root = Path(paths['train_data_root']).resolve()
    production_dirs = [REPO_ROOT, data_root] + [
        Path(paths[key]).resolve() for key in ('checkpoint_dir', 'teacher_cache_dir', 'log_dir')
        if paths[key]
    ]
    if any(out == path or path in out.parents for path in production_dirs):
        raise ValueError('Choose --out outside the repository, production data and production outputs.')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose a new or empty smoke directory: {out}')

    by_scene = defaultdict(lambda: defaultdict(list))
    for item in enumerate_training_pairs(data_root):
        ref, target, matrix = (
            Path(item[key]).relative_to(data_root)
            for key in ('image0_path', 'image1_path', 'affine_matrix_path')
        )
        by_scene[ref.parts[0]][ref.parent].append((ref, target, matrix))
    rng = random.Random(SEED)
    eligible = sorted(scene for scene, leaves in by_scene.items()
                      if any(len(pairs) >= 4 for pairs in leaves.values()))
    if len(eligible) < 8:
        raise ValueError(f'This test needs 8 distinct scenes with at least 4 targets; found {len(eligible)}.')
    selected = rng.sample(eligible, 8)
    out.mkdir(parents=True, exist_ok=True)
    selections = []
    for split, scenes, count in [('train', selected[:4], 4), ('holdout', selected[4:], 2)]:
        for scene in scenes:
            leaves = by_scene[scene]
            leaf = rng.choice(sorted(leaf for leaf, pairs in leaves.items() if len(pairs) >= count))
            for ref, target, matrix in sorted(rng.sample(sorted(leaves[leaf]), count)):
                selections.append((split, scene, ref, target, matrix))
    if profile == 'pilot':
        # Draw the original split first so that changing the amount of training
        # data cannot change the holdout RNG state or the order of its 8 pairs.
        holdout = [selection for selection in selections if selection[0] == 'holdout']
        selections = []
        pilot_rng = random.Random(SEED + 1)
        for scene in selected[:4]:
            leaves = [sorted(pairs) for _, pairs in sorted(by_scene[scene].items())]
            pilot_rng.shuffle(leaves)
            for pairs in leaves:
                pilot_rng.shuffle(pairs)
            if sum(map(len, leaves)) < 24:
                raise ValueError(f'The preset training scene {scene} has fewer than 24 pairs.')
            # Visit each reference once per round before reusing one.
            count = 0
            while count < 24:
                for pairs in leaves:
                    if pairs:
                        selections.append(('train', scene, *pairs.pop()))
                        count += 1
                    if count == 24:
                        break
        selections.extend(holdout)
    rows = []
    for split, scene, ref, target, matrix in selections:
        for relative in (ref, target, matrix):
            dest = out / split / relative
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(data_root / relative, dest)
        rows.append(dict(zip(PAIR_FIELDS, (split, scene, ref.as_posix(),
                                           target.as_posix(), matrix.as_posix()))))
    with (out / 'split.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    checkpoints = out / 'checkpoints'
    student = checkpoints / 'repvit_dino'
    # The smoke run owns its two short schedules and never edits the full run.
    for stage in ('pretrain', 'finetune'):
        source = paths[f'{stage}_config']
        stage_settings = yaml.safe_load(Path(source).read_text(encoding='utf-8-sig'))
        stage_settings['TRAINER'].update(SEED=SEED, SAVE_LAST=True, SAVE_EVERY_N_EPOCHS=1,
                                         EARLY_STOP_ENABLED=False, ACCELERATOR='gpu', DEVICES=1,
                                         NUM_NODES=1, NUM_WORKERS=0, ACCUMULATE_GRAD_BATCHES=1,
                                         RUN_NAME=profile, MAX_EPOCHS=PROFILES[profile][stage],
                                         BATCH_SIZE=PROFILES[profile]['batch'])
        if stage == 'pretrain':
            stage_settings.setdefault('TEACHER', {}).update(ENABLED=True, WEIGHT=0.05,
                                                            RAMP_EPOCHS=5, STOP_EPOCH=10)
        destination = out / f'{stage}.yml'
        destination.write_text(yaml.safe_dump(stage_settings, sort_keys=False), encoding='utf-8')
        paths[f'{stage}_config'] = str(destination)
    paths.update(train_data_root=str(out / 'train'), teacher_cache_dir=str(out / 'teacher_cache'),
                 checkpoint_dir=str(checkpoints), log_dir=str(out / 'training'),
                 demo_output_dir=str(out / 'matches'), pretrain_init_checkpoint=None,
                 pretrain_resume_checkpoint=None, finetune_resume_checkpoint=None,
                 finetune_init_checkpoint=str(student / 'pretrain' / profile / 'last.ckpt'),
                 matcher_checkpoint=str(student / 'finetune' / profile / 'last.ckpt'))
    with (out / 'paths.yml').open('x', encoding='utf-8') as stream:
        yaml.safe_dump({'paths': paths}, stream, sort_keys=False, allow_unicode=True)
    print(f'{profile}: seed {SEED}, {len(rows)-8} training pairs and 8 held-out pairs across 8 scenes. {out / "split.csv"}')


def training_history(paths, label):
    history = {}
    for stage in ('pretrain', 'finetune'):
        stage_config = load_stage_config(paths, stage).TRAINER
        events = EventAccumulator(str(Path(paths['log_dir']) / label / stage / stage_config.RUN_NAME / 'version_0'))
        events.Reload()
        metrics = {}
        for metric in ('loss_match', 'loss_teacher'):
            entries = events.Scalars(f'train/epoch_{metric}')
            metrics[metric] = [float(entry.value) for entry in entries]
            expected_epochs = stage_config.MAX_EPOCHS
            if len(entries) != expected_epochs or not all(math.isfinite(entry.value) for entry in entries):
                raise ValueError(f'{label}/{stage} has missing or nonfinite {metric}: {metrics[metric]}')
        history[stage] = metrics
    return history


def score(out, checkpoint, label, device, size, trained_here):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', label):
        raise ValueError('Use a model label containing only letters, numbers, dot, underscore or hyphen.')
    paths = load_paths(out / 'paths.yml')
    if Path(paths['train_data_root']) != out / 'train' or REPO_ROOT in (out, *out.parents):
        raise ValueError('Use --out from the prepare command.')
    config = load_stage_config(paths, 'finetune')
    resize = size if size is not None else config.DATASET.MGDPT_IMG_RESIZE
    df, pad = config.DATASET.MGDPT_DF, config.DATASET.MGDPT_IMG_PAD
    with (out / 'split.csv').open(newline='', encoding='utf-8') as stream:
        heldout = [row for row in csv.DictReader(stream) if row['split'] == 'holdout']
    if not heldout:
        raise ValueError('No held-out pairs in split.csv.')
    csv_path, summary_path = out / f'score-{label}-pairs.csv', out / f'score-{label}-summary.yml'
    if csv_path.exists() or summary_path.exists():
        raise FileExistsError(f'A score already uses label {label}; select a new label.')
    torch.manual_seed(SEED)
    matcher = load_matcher(checkpoint, device=device, half=False)
    results = []
    with torch.inference_mode():
        for row in heldout:
            batch = {}
            for index in (0, 1):
                image, mask, scale = read_clean_gray(out / 'holdout' / row[f'image{index}'], resize, df, pad)
                batch[f'image{index}'] = image[None].to(device)
                # DGIM applies scale after fine matching, returning original pixels.
                batch[f'scale{index}'] = scale[None].to(device)
                if mask is not None:
                    batch[f'mask{index}'] = F.interpolate(
                        mask[None, None].to(device, dtype=torch.float32),
                        scale_factor=1 / config.DGIM.RESOLUTION[0], mode='nearest')[0].bool()
            matcher(batch)
            p0, p1 = (batch[f'mkpts{k}_f'].double().cpu().numpy() for k in (0, 1))
            h = np.loadtxt(out / 'holdout' / row['homography'])
            projected = np.column_stack((p0, np.ones(len(p0)))) @ h.T
            valid = np.isfinite(projected).all(axis=1) & (np.abs(projected[:, 2]) > 1e-12)
            error = np.full(len(p0), np.inf)
            error[valid] = np.linalg.norm(projected[valid, :2] / projected[valid, 2:] - p1[valid], axis=1)
            correct = int(np.count_nonzero(error <= 3.0))
            results.append(dict(row, matches=len(p0), correct_at_3px=correct,
                                precision_at_3px=correct / len(p0) if len(p0) else None))
    total = sum(row['matches'] for row in results)
    correct = sum(row['correct_at_3px'] for row in results)
    summary = dict(label=label, checkpoint=str(Path(checkpoint).resolve()), size=resize, seed=SEED,
                   heldout_pairs=len(results), zero_match_pairs=sum(r['matches'] == 0 for r in results),
                   raw_matches=total, correct_at_3px=correct, precision_at_3px=correct / total if total else None)
    if trained_here:
        summary['training'] = training_history(paths, label)
    else:
        summary['training'] = 'External checkpoint, evaluated only; original training budget.'
    with csv_path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    with summary_path.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(summary, stream, sort_keys=False)
    print(yaml.safe_dump(summary, sort_keys=False), end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('prepare')
    setup.add_argument('--out', type=Path, required=True)
    setup.add_argument('--paths', help='Optional source paths YML; defaults to current server settings.')
    setup.add_argument('--profile', choices=tuple(PROFILES), default='smoke')
    evaluate = commands.add_parser('score')
    evaluate.add_argument('--out', type=Path, required=True)
    evaluate.add_argument('--checkpoint', type=Path, required=True)
    evaluate.add_argument('--label', required=True)
    evaluate.add_argument('--device', default='cuda')
    evaluate.add_argument('--trained-here', action='store_true', help='include this smoke run\'s TensorBoard epoch losses')
    evaluate.add_argument('--size', type=int, help='Resize long edge; defaults to the finetune config.')
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if args.command == 'prepare':
        prepare(out, args.paths, args.profile)
    else:
        score(out, args.checkpoint.expanduser().resolve(), args.label, args.device, args.size, args.trained_here)


if __name__ == '__main__':
    main()
