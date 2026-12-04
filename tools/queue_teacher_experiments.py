"""Watch one specified RepVGG ablation and launch its follow-up experiments."""
import argparse
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from tools.guided_process import matches

PYTHON = sys.executable
WINDOW = 'teacher-search'
CONTROL = 'repvit_no_teacher_full'
POLL = 30
log = logging.getLogger('teacher-queue')


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def snapshot(path, data):
    if path.exists():
        if read_yaml(path) != data:
            raise RuntimeError(f'Existing experiment configuration differs: {path}')
        return
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding='utf-8')


def state(path, status, **fields):
    payload = json.dumps(dict(status=status, **fields), ensure_ascii=False, indent=2)
    if path.is_file() and path.read_text(encoding='utf-8') == payload:
        return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(payload, encoding='utf-8')
    tmp.replace(path)
    log.info('%s: %s', path.stem, status)


def final_epoch(run, arm):
    """Both the success exit marker and the configured final checkpoint must exist."""
    folder = run / arm
    marker = folder / 'train.exit'
    pointer = folder / 'finetune-checkpoint.txt'
    if not marker.exists() or marker.read_text().strip() != '0' or not pointer.exists():
        return False
    checkpoint = Path(pointer.read_text().strip())
    epochs = read_yaml(folder / 'finetune.yml')['TRAINER']['MAX_EPOCHS']
    return (checkpoint.is_file() and checkpoint.parent.name == run.name
            and checkpoint.parent.parent.name == 'finetune'
            and checkpoint.parent.parent.parent.name == arm
            and checkpoint.name.startswith(f'epoch={epochs:03d}-step='))


def gpu_uuid(index):
    return subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-gpu=uuid',
                                    '--format=csv,noheader'], text=True).strip()


def compute_pids(index):
    listing = subprocess.check_output(['nvidia-smi', '-i', str(index),
                                       '--query-compute-apps=pid,process_name',
                                       '--format=csv,noheader,nounits'], text=True)
    pids = []
    for line in listing.splitlines():
        pid, _, process = line.partition(',')
        if pid.strip().isdigit() and Path(process.strip()).name != 'ToDesk_Session':
            pids.append(int(pid))
    return pids


def wait_available(index, ready=lambda: True):
    # Two checks also cover the brief hand-over from the previous training process to its scorer.
    quiet = 0
    while quiet < 2:
        quiet = quiet + 1 if ready() and not compute_pids(index) else 0
        if quiet < 2:
            time.sleep(POLL)


def guided_process(run, uuid, pid):
    return matches(REPO, run, uuid, pid)


def evidence_current(run, decision):
    if decision.get('run') != run.name or not decision.get('switch_gpu1'):
        return False
    checkpoint_dir = Path(load_paths(run / 'paths.yml')['checkpoint_dir'])
    saved = []
    for arm in ('repvgg', 'repvgg_dino'):
        folder = checkpoint_dir / arm / 'finetune' / run.name
        saved.append({int(p.name[6:].split('-')[0]) for p in folder.glob('epoch=*-step=*.ckpt')})
    return (sorted(saved[0] & saved[1]) == decision['common_epochs']
            and max(saved[1], default=None) == decision['latest_teacher_epoch'])


def signal_guided(run, decision):
    uuid = gpu_uuid(1)
    for pid in compute_pids(1):
        if guided_process(run, uuid, pid) and evidence_current(run, decision):
            stopped = subprocess.check_output(['/usr/bin/python3', str(REPO / 'tools/guided_process.py'),
                                              str(REPO), str(run), uuid, str(pid)], text=True)
            if stopped.strip() == '1':
                return pid
    return None


def command(args, output, gpu=None):
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    if gpu is not None:
        env.update(CUDA_VISIBLE_DEVICES=gpu_uuid(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID')
    with output.open('a', encoding='utf-8') as stream:
        stream.write('\n' + ' '.join(str(x) for x in args) + '\n')
        stream.flush()
        subprocess.run(list(map(str, args)), cwd=REPO, env=env, check=True,
                       stdout=stream, stderr=subprocess.STDOUT)


def fallback_needed(run, arm):
    marker = run / arm / 'train.exit'
    return marker.exists() and not final_epoch(run, arm)


def prior_scoring_finished(run, arm):
    if (run / arm / 'score.exit').is_file():
        return True
    # Training finished successfully; an old scoring wrapper can disappear
    # before it writes score.exit. Require a quiet card and a hand-over grace.
    marker = run / arm / 'train.exit'
    return marker.is_file() and time.time() - marker.stat().st_mtime > 180


def sweep_after_baseline(run, out):
    status = out / 'gpu0.json'
    state(status, 'waiting_for_natural_baseline_finish', run=str(run))
    while not final_epoch(run, 'repvgg'):
        if fallback_needed(run, 'repvgg'):
            state(status, 'baseline_stopped_without_final_checkpoint')
            return
        time.sleep(POLL)
    # The original launcher has its own end-of-run scorer; let it finish first.
    wait_available(0, lambda: prior_scoring_finished(run, 'repvgg'))
    state(status, 'running_sweep', gpu=0)
    command([PYTHON, 'tools/teacher_sweep.py', '--run-dir', out / ('sweep_' + run.name),
             '--paths', out / 'paths.yml'], out / 'sweep.log', gpu=0)
    state(status, 'sweep_finished', gpu=0)


def score_original(run, out, reuse):
    status = out / 'old_scores.json'
    ckpts = Path(load_paths(run / 'paths.yml')['checkpoint_dir'])
    last_scan = None
    while True:
        files = list(ckpts.glob(f'*/*/{run.name}/*.ckpt')) + list(run.glob('*/*-checkpoint.txt'))
        files += list(run.glob('*/*.exit'))
        if reuse and reuse.is_file():
            files.append(reuse)
        signature = [(p, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(files)]
        args = [PYTHON, 'tools/score_training_epochs.py', '--run-dir', run,
                '--output-dir', out / 'epoch_scores']
        if reuse is not None and reuse.is_file():
            args.extend(['--reuse-results', reuse])
            # The existing evaluator is already assigned its four terminal weights.
            # If it exits or stalls after a terminal checkpoint, fall back to scoring ourselves.
            now = time.time()
            final_missing = any(final_epoch(run, arm) and
                                now - (run / arm / 'finetune-checkpoint.txt').stat().st_mtime > 360
                                for arm in ('repvgg', 'repvgg_dino'))
            if not final_missing:
                args.extend(['--defer-epoch', '25'])
        scan = (signature, args)
        if last_scan == scan:
            time.sleep(POLL)
            continue
        try:
            command(args, out / 'old_scores.log', gpu=0)
        except subprocess.CalledProcessError as exc:
            state(status, 'retrying_epoch_scan', code=exc.returncode)
            time.sleep(POLL)
            continue
        decision = json.loads((out / 'epoch_scores' / 'decision.json').read_text())
        last_scan = scan if not decision['pending_epochs'] else None
        state(status, 'watching', common_epochs=decision['common_epochs'])
        if all(final_epoch(run, arm) or fallback_needed(run, arm)
               for arm in ('repvgg', 'repvgg_dino')):
            # The last pointers can appear just after the previous scan.
            rows = json.loads((out / 'epoch_scores' / 'results.json').read_text())
            scored = {str(Path(row['checkpoint']).resolve()) for row in rows}
            inventory = json.loads((out / 'epoch_scores' / 'inventory.json').read_text())
            known = {str(Path(row['checkpoint']).resolve()) for row in inventory}
            errors_file = out / 'epoch_scores' / 'errors.json'
            errors = json.loads(errors_file.read_text()) if errors_file.is_file() else {}
            if all(str(Path((run/arm/'finetune-checkpoint.txt').read_text().strip()).resolve()) in scored
                   for arm in ('repvgg','repvgg_dino') if final_epoch(run,arm)) and known <= scored and not errors and not decision['pending_epochs']:
                state(status, 'completed', common_epochs=decision['common_epochs'])
                return
            if errors and known <= scored | set(errors):
                state(status, 'completed_with_errors', errors=errors)
                return
        time.sleep(POLL)


def score_control_stage(control, stage, archives, archive_path):
    failed = {}
    for checkpoint in archives:
        epoch = int(checkpoint.name[6:].split('-')[0])
        target = control / 'scores' / stage / f'epoch-{epoch:03}.json'
        target.parent.mkdir(exist_ok=True, parents=True)
        try:
            command([PYTHON, 'tools/score_training_epochs.py', '--checkpoint', checkpoint,
                     '--test-zip', archive_path, '--output', target],
                    control / 'scores.log', gpu=0)
        except subprocess.CalledProcessError as exc:
            failed[str(checkpoint)] = exc.returncode
    return failed


def train_control_stages(out, paths, settings, scorer, futures):
    control = out / CONTROL
    control.mkdir(exist_ok=True)
    paths.update(train_pairs_manifest=None, pretrain_init_checkpoint=None,
                 pretrain_resume_checkpoint=None, finetune_init_checkpoint=None, finetune_resume_checkpoint=None)
    snapshot(control / 'paths.yml', {'paths': paths})
    previous = None
    for stage in ('pretrain', 'finetune'):
        trainer = {**settings['TRAINER'], **settings[stage], 'STAGE': stage,
                   'EXP_NAME': CONTROL, 'RUN_NAME': out.name}
        cfg = {'DGIM': {'BACKBONE_TYPE': 'RepViT'}, 'TRAINER': trainer,
               'DATASET': {'MGDPT_IMG_RESIZE': 512}, 'TEACHER': settings['TEACHER']}
        cfgpath = control / (stage + '.yml')
        snapshot(cfgpath, cfg)
        ckpts = Path(paths['checkpoint_dir']) / CONTROL / stage / out.name
        archives = sorted(ckpts.glob('epoch=*-step=*.ckpt'))
        last = archives[-1] if archives else None
        if last is None or not last.name.startswith(f"epoch={trainer['MAX_EPOCHS']:03d}-"):
            args = [PYTHON, 'train.py', '--config', cfgpath, '--paths', control / 'paths.yml',
                    '--stage', stage, '--gpu-headroom-gb', '3']
            if last:
                args += ['--resume', last]
            else:
                args += ['--fresh']
                if previous:
                    args += ['--pretrained', previous]
            try:
                command(args, control / (stage + '.log'), gpu=1)
            finally:
                available = sorted(ckpts.glob('epoch=*-step=*.ckpt'))
                futures.append(scorer.submit(score_control_stage, control, stage,
                                             available, paths['ablation_test_zip']))
        else:
            futures.append(scorer.submit(score_control_stage, control, stage,
                                         archives, paths['ablation_test_zip']))
        archives = sorted(ckpts.glob('epoch=*-step=*.ckpt'))
        epochs = [int(re.match(r'epoch=(\d+)-', p.name).group(1)) for p in archives]
        if epochs != list(range(1, trainer['MAX_EPOCHS'] + 1)):
            raise RuntimeError(f'Incomplete {CONTROL}/{stage} archives: {epochs}')
        previous = archives[-1]


def run_control(out):
    paths = load_paths(out / 'paths.yml')
    settings = read_yaml(Path(paths['repvit_control_config']))
    futures = []
    with ThreadPoolExecutor(max_workers=1) as scorer:
        train_control_stages(out, paths, settings, scorer, futures)
    failures = {path: code for f in futures for path, code in f.result().items()}
    if failures:
        state(out / 'control-score-errors.json', 'incomplete_scores', errors=failures)
        raise RuntimeError(f'{len(failures)} control checkpoint(s) could not be scored')


def control_after_decision(run, out, after_finish):
    status = out / 'gpu1.json'
    signal_record = out / 'guided-stop.json'
    state(status, 'checking_finetune_evidence', natural_fallback=after_finish)
    while not signal_record.exists():
        decision_file = out / 'epoch_scores' / 'decision.json'
        decision = {}
        if decision_file.is_file():
            decision = json.loads(decision_file.read_text())
            if evidence_current(run, decision):
                if final_epoch(run, 'repvgg_dino'):
                    break
                pid = signal_guided(run, decision)
                if pid is not None:
                    state(signal_record, 'stopped_guided_finetune', pid=pid, evidence=decision)
                    break
        if final_epoch(run, 'repvgg_dino'):
            if after_finish:
                break
            watcher = out / 'old_scores.json'
            if watcher.exists() and json.loads(watcher.read_text())['status'] in ('completed','completed_with_errors'):
                state(status, 'insufficient_evidence_for_switch', decision=decision)
                return
        elif fallback_needed(run, 'repvgg_dino'):
            state(status, 'prior_guided_run_stopped_unexpectedly')
            return
        time.sleep(POLL)
    wait_available(1, lambda: signal_record.exists() or prior_scoring_finished(run, 'repvgg_dino'))
    state(status, 'running_full_data_repvit', gpu=1, batch=3, teacher=False)
    run_control(out)
    state(status, 'full_data_repvit_finished', gpu=1)


def supervise(name, fn, out, *args):
    try:
        fn(*args)
    except Exception as exc:
        log.exception('%s', name)
        state(out / (name + '.json'), 'failed', detail=str(exc))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--after-run', type=Path, required=True)
    cli.add_argument('--run-dir', type=Path, required=True)
    cli.add_argument('--reuse-results', type=Path)
    cli.add_argument('--control-after-finish', action='store_true')
    cli.add_argument('--serve', action='store_true')
    args = cli.parse_args()
    run = args.after_run.resolve(strict=True)
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not args.serve:
        argv = [PYTHON, '-u', str(Path(__file__).resolve()), *sys.argv[1:], '--serve']
        exists = subprocess.run(['tmux','has-session','-t','=xipipei'], stderr=subprocess.DEVNULL).returncode == 0
        tmux = (['tmux','new-window','-d','-t','=xipipei:'] if exists else
                ['tmux','new-session','-d','-s','xipipei'])
        if exists and WINDOW in subprocess.check_output(['tmux','list-windows','-t','=xipipei','-F','#{window_name}'],text=True).splitlines():
            raise SystemExit(f'tmux window xipipei:{WINDOW} already exists')
        subprocess.run([*tmux, '-n', WINDOW, '-c', str(REPO), *argv], check=True)
        print(f'tmux xipipei:{WINDOW} | {out}')
        return
    with (out/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(),
                            logging.FileHandler(out/'queue.log')])
        snapshot(out/'paths.yml', {'paths':load_paths(run/'paths.yml')})
        log.info('Watching %s. Logs and status: %s', run, out)
        with ThreadPoolExecutor(max_workers=3) as ex:
            work=[('old_scores', score_original, (run,out,args.reuse_results)),
                  ('gpu0', sweep_after_baseline, (run,out)),
                  ('gpu1', control_after_decision, (run,out,args.control_after_finish))]
            futures=[ex.submit(supervise,name,fn,out,*a) for name,fn,a in work]
            for future in futures:
                future.result()


if __name__ == '__main__':
    main()
