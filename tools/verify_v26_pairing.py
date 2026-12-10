"""Audit the exact common initial state and expected training order of the eight v26 arms on CPU."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from src.config.training import load_stage_config
from src.lightning.data import epoch_loader
from src.lightning.lightning_dgim import PL_DGIM
from src.utils.reproducibility import pair_order_digest
from tools.run_v22 import load_settings, manifest, spec, stage_config, training_targets
from tools.score_training_epochs import atomic_json
from tools.teacher_sweep import read_yaml, write_yaml
from tools.verify_v22 import digest_state


def fingerprints(matcher):
    tensors = dict(matcher.named_parameters())
    tensors.update(matcher.named_buffers())
    return {k: digest_state(v) for k, v in tensors.items()}


def compare(reference, candidate, label):
    mismatched = [key for key, value in reference.items() if candidate.get(key) != value]
    if mismatched:
        raise ValueError(f'{label}: initial tensors differ or are missing: {mismatched[:10]}')
    return digest_state(reference)


def expected_order(pairs, batch, seed, epochs):
    # Read indices through the actual DataLoader, which consumes a worker base
    # seed before its sampler first draws a permutation. A bare randperm differs.
    return [pair_order_digest(torch.cat(list(epoch_loader(range(len(pairs)), batch, 0, False, seed, epoch))))
            for epoch in range(epochs)]


def audit(paths, config_file, targets):
    settings = load_settings(paths, config_file)
    seed = settings['seed']
    observed, names, arm_details = {}, {}, {}
    sample_plans = set()
    with TemporaryDirectory() as temp:
        stage_file = Path(temp) / 'audit.yml'
        for gpu in (0, 1):
            for name in settings[f'gpu{gpu}']:
                arm = spec(settings, name, settings['batch'])
                for stage in ('pretrain', 'finetune'):
                    cfg = stage_config(settings, arm, f'gpu{gpu}', stage, settings['full'][stage])
                    write_yaml(stage_file, cfg)
                    cfg = load_stage_config(paths, stage, stage_config=str(stage_file))
                    if not (cfg.DATASET.PAIRED_AUGMENTATION and cfg.DATASET.PAIRED_WINDOW_SAMPLING):
                        raise ValueError(f'{name}/{stage} has unpaired augmentations or window sampling')
                    sample_plans.add((cfg.TRAINER.SEED, cfg.TRAINER.BATCH_SIZE, cfg.TRAINER.NUM_WORKERS))
                    if stage == 'pretrain':
                        torch.manual_seed(cfg.TRAINER.SEED)
                        model = PL_DGIM(cfg)
                        observed[name] = fingerprints(model.matcher)
                        del model
                names[name] = (arm['backbone'], arm['teacher']['ENABLED'])
    if sample_plans != {(seed, settings['batch'], 0)}:
        raise ValueError(f'Inconsistent single-process sampling: {sample_plans}')
    references = {backbone: observed[n] for n, (backbone, teacher) in names.items() if not teacher}
    base = references['RepVGG']
    head = {k: v for k, v in base.items() if not k.startswith('backbone.')}
    for name, fingerprint in observed.items():
        backbone, _ = names[name]
        family = 'LSNet' if backbone == 'LSNet' else 'RepVGG'
        reference = references[family]
        if backbone in ('LSNet', 'RepVGG') and set(fingerprint) != set(reference):
            raise ValueError(f'{name}: changing the teacher altered matcher structure')
        arm_details[name] = {
            'backbone': backbone, 'reference': family,
            'common_tensors': len(reference), 'common_sha256': compare(reference, fingerprint, name),
            'head_tensors': len(head), 'head_sha256': compare(head, fingerprint, name),
            'full_matcher_sha256': digest_state(fingerprint),
            'new_tensors': sorted(fingerprint.keys() - reference.keys()),
        }
    epochs = max(settings['full'].values())
    return {'seed': seed, 'batch': settings['batch'], 'pairs': len(targets),
            'manifest_sha256': manifest(targets)['selection_sha256'], 'arms': arm_details,
            'pair_order_sha256_by_epoch_1_based': expected_order(targets, settings['batch'], seed, epochs)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--paths', type=Path)
    cli.add_argument('--config', type=Path, default=REPO / 'configs/v26_full.yml')
    cli.add_argument('--manifest', type=Path, help='Use a frozen train.yml; by default enumerate the full BIT set.')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    paths = load_paths(args.paths)
    targets = read_yaml(args.manifest)['targets'] if args.manifest else training_targets(paths['train_data_root'])
    report = audit(paths, args.config, targets)
    atomic_json(args.output, report)
    for name, r in report['arms'].items():
        print(f"{name}: {r['common_tensors']} tensors match {r['reference']}, common SHA256 {r['common_sha256']}")
    print(f"{report['pairs']} pairs, {len(report['pair_order_sha256_by_epoch_1_based'])} epoch orders: {args.output}")


if __name__ == '__main__':
    main()
