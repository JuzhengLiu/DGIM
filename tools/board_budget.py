"""Measure total physical-board memory during training, including other processes."""
import subprocess


def run_limited(command, cwd, env, stream, gpu, limit_gb):
    fields = ['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used', '--format=csv,noheader,nounits']
    peak = int(subprocess.check_output(fields, text=True).strip()) * 2**20 / 1e9
    if limit_gb is not None and peak >= limit_gb:
        raise RuntimeError(f'GPU {gpu} already at {peak:.3f} GB')
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT) as train:
        try:
            with subprocess.Popen([*fields, '--loop-ms=100'], stdout=subprocess.PIPE, text=True) as monitor:
                try:
                    for line in monitor.stdout:
                        if not line.strip().isdigit():
                            raise RuntimeError(f'GPU {gpu} memory monitor: {line.strip()}')
                        peak = max(peak, int(line) * 2**20 / 1e9)
                        if limit_gb is not None and peak >= limit_gb:
                            raise RuntimeError(f'GPU {gpu} board budget: sampled {peak:.3f} GB (limit {limit_gb:.3f})')
                        if train.poll() is not None:
                            break
                    else:
                        raise RuntimeError(f'GPU {gpu} memory monitor ended before training')
                finally:
                    monitor.terminate()
        finally:
            if train.poll() is None:
                train.kill()
        if train.wait():
            raise subprocess.CalledProcessError(train.returncode, command)
    return peak
