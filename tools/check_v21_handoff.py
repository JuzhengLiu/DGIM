"""Exercise a real V21Queue P1 → resumed P2 → fresh F1 on one physical card.

Example: python tools/check_v21_handoff.py --gpu 0 --run-dir outputs/pilot0
         --calibration outputs/pilot0/calibration.yml --paths configs/paths.local.yml

Use separate pilot directories on the two cards. Only handoff-verified.json is
retained; all three one-minibatch checkpoints and their full test diagnostics
are temporary. The outer tmux log retains the training log tail on failure.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from tools.paired_experiments import score_path
from tools.run_v21 import V21Queue, arm_name, load_settings, make_arm, validation_path
from tools.score_training_epochs import atomic_json, digest
from tools.teacher_sweep import build_subset, read_yaml, write_yaml
from tools.v21_validation import build_manifest


def require(test, message):
    if not test:
        raise ValueError(message)


def read_record(path):
    return json.loads(path.read_text(encoding='utf-8'))


def diagnostic_totals(rows):
    counts = dict.fromkeys(('coarse_gt', 'coarse_top1_truth', 'coarse_above_truth',
                            'coarse_hits', 'fine_windows', 'retained_windows'), 0)
    for key, row in rows.items():
        require(all(type(row[k]) is int and row[k] >= 0 for k in counts),
                f'Invalid match counts for {key}')
        require(row['coarse_above_truth'] <= row['coarse_top1_truth'] <= row['coarse_gt']
                and row['retained_windows'] <= row['fine_windows'], f'Inconsistent match counts for {key}')
        for k in counts:
            counts[k] += row[k]
    return counts


def verify_epoch(rec, gpu, case, stage, epoch, batch, parent, manifest, selection):
    import torch

    step = epoch
    checkpoint = Path(rec['checkpoint'])
    require((rec['physical_gpu'], rec['stage'], rec['epoch'], rec['step'], rec['batch']) ==
            (gpu, stage, epoch, step, batch), f'Unexpected score identity at {stage}{epoch}')
    require(rec['parent'] == (str(parent) if stage == 'finetune' else None),
            f'Unexpected checkpoint parent at {stage}{epoch}')
    require(checkpoint.stat().st_size == rec['checkpoint_size'] > 0
            and digest(checkpoint) == rec['checkpoint_sha256'], f'Checkpoint identity changed: {checkpoint}')
    saved = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    runtime = saved['training_runtime']
    require(runtime['num_training_batches'] == runtime['steps_per_epoch'] == 1,
            f'Expected one physical batch and one optimizer step at {stage}{epoch}')
    optimizer_step = max(int(state['step']) for state in saved['optimizer_states'][0]['state'].values())
    require(optimizer_step == step, f'Optimizer state step {optimizer_step} differs from {step}')
    require(saved['training_config']['DATASET']['MGDPT_IMG_RESIZE'] == 512, 'Expected DGIM 512px training')
    losses = rec['epoch_losses']
    required = {'loss', 'loss_match', 'loss_c', 'loss_f', 'loss_sub', 'loss_teacher'}
    if case == 'B6' and stage == 'pretrain':
        required.update(('guide/rescue_candidates', 'guide/rescue_points', 'guide/rescue_loss'))
    require(required.issubset(losses) and all(math.isfinite(x) for x in losses.values()),
            f'Missing or nonfinite TensorBoard scalars at {stage}{epoch}: {sorted(losses)}')
    rows = rec['diagnostics']['per_pair']
    require(len(rows) == rec['metrics']['pairs'] == 890 and all(math.isfinite(v) for v in rec['metrics'].values()),
            f'Incomplete public archive evaluation at {stage}{epoch}')
    require(0 < rec['training_peak_GB'] < 28.85, f'Unexpected sampled board peak {rec["training_peak_GB"]}')
    receipt = {k:rec[k] for k in ('physical_gpu', 'stage', 'epoch', 'step', 'backbone', 'batch',
                                  'training_peak_GB', 'checkpoint_size', 'checkpoint_sha256',
                                  'metrics', 'epoch_losses')}
    receipt.update(optimizer_step=optimizer_step, public_counts=diagnostic_totals(rows))
    if selection is not None:
        require(selection['manifest_sha256'] == manifest['sha256'] and
                selection['checkpoint_mtime_ns'] == checkpoint.stat().st_mtime_ns and
                selection['checkpoint'] == str(checkpoint), 'Selection endpoints do not match the checkpoint')
        receipt['selection'] = {}
        for condition in ('clean', 'stress'):
            data = selection[condition]
            require(data['pairs'] == 135 and set(data['per_pair']) == set(manifest['pairs'])
                    and len(data['per_reference']) == 15, f'Incomplete BIT holdout: {condition}')
            receipt['selection'][condition] = {k:data[k] for k in
                                               ('pairs', 'successes', 'pre', 'ncm', 'sr', 'rmse_px')}
            receipt['selection'][condition]['counts'] = diagnostic_totals(data['per_pair'])
    return receipt


def verify(root, gpu, paths, settings, batches):
    from openpyxl import load_workbook

    case = ('A9', 'B6')[gpu]
    batch = batches[case]
    name = arm_name(case, batch)
    full = build_subset(paths['train_data_root'], settings['subset_seed'])
    require(full['selected'] == 2409 and full['selection_sha256'] == settings['subset_sha256'],
            'Unexpected training manifest for the v21 pilot')
    manifest = build_manifest(paths['train_data_root'], full, root/'selection_manifest.yml')
    selected = full['targets'][::len(full['targets'])//batch][:batch]
    write_yaml(root/'train.yml', {'targets':selected})
    paths.update(train_pairs_manifest=str(root/'train.yml'), checkpoint_dir=str(root/'checkpoints'),
                 log_dir=str(root/'logs'), pretrain_init_checkpoint=None, finetune_init_checkpoint=None,
                 pretrain_resume_checkpoint=None, finetune_resume_checkpoint=None)
    write_yaml(root/'paths.yml', {'paths':paths})
    settings['screen'] = {'pretrain':2, 'finetune':1}
    arm = make_arm(settings, case, batch)
    arm['name'] = name
    if case == 'B6':
        arm['teacher'].update(START_EPOCH=0, RAMP_EPOCHS=1, STOP_EPOCH=2)
    q = V21Queue(root, gpu, paths, settings, batches)
    pre = q.stage(arm, 'screen', 'pretrain')
    fine = q.stage(arm, 'screen', 'finetune', parent=pre)
    epochs = []
    for stage, epoch in (('pretrain', 1), ('pretrain', 2), ('finetune', 1)):
        result = read_record(score_path(root, name, 'screen', stage, epoch))
        selection = None
        if (stage, epoch) != ('pretrain', 1):
            require(Path(result['checkpoint']) == (pre if stage == 'pretrain' else fine),
                    f'Queue endpoint mismatch at {stage}{epoch}')
            selection = read_record(validation_path(root, name, 'screen', stage, epoch))
        epochs.append(verify_epoch(result, gpu, case, stage, epoch, batch, pre, manifest, selection))
    book = load_workbook(root/'epoch_metrics.xlsx', read_only=True, data_only=True)
    try:
        rows = list(book['逐轮结果'].values)[1:]
        require([(r[1], r[2], r[3]) for r in rows] == [('预训练',1,890),('预训练',2,890),('微调',1,890)],
                'Epoch workbook does not contain the three complete, ordered evaluations')
        for row, measured in zip(rows, epochs):
            require(math.isclose(row[4], measured['metrics']['pre'], abs_tol=1e-12),
                    'Workbook precision differs from the saved result')
    finally:
        book.close()
    return {'case':case, 'gpu':gpu, 'batch':batch, 'subset_sha256':full['selection_sha256'],
            'selection_sha256':manifest['sha256'], 'public_zip_sha256':q.test_hash,
            'finetune_parent_sha256':epochs[1]['checkpoint_sha256'], 'workbook_rows':len(rows), 'epochs':epochs}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gpu', required=True, type=int, choices=(0,1))
    cli.add_argument('--run-dir', required=True, type=Path)
    cli.add_argument('--calibration', required=True, type=Path)
    cli.add_argument('--paths', type=Path)
    cli.add_argument('--config', type=Path)
    args = cli.parse_args()
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = load_paths(args.paths)
    settings = load_settings(args.config or paths.get('v21_experiments_config'))
    calibration = read_yaml(args.calibration)
    require(calibration['gpu'] == args.gpu, 'Calibration describes the other physical GPU')
    with TemporaryDirectory(prefix='handoff-', dir=out) as temp:
        root = Path(temp)
        try:
            receipt = verify(root, args.gpu, paths, settings, calibration['batches'])
        except Exception:
            for log in sorted(root.rglob('*.txt')):
                with log.open('rb') as f:
                    f.seek(max(0, log.stat().st_size-4000))
                    print(f'{log}\n{f.read().decode("utf-8", errors="replace")}', flush=True)
            raise
    target = out/'handoff-verified.json'
    atomic_json(target, receipt)
    peaks = [e['training_peak_GB'] for e in receipt['epochs']]
    print(f'VERIFIED {receipt["case"]}, batch {receipt["batch"]}, P1/P2/F1 peaks {peaks} GB: {target}', flush=True)


if __name__ == '__main__':
    main()
