"""Signal a verified single GPU 1 training process using Linux's process descriptor."""
import os
from pathlib import Path
import signal
import sys


def matches(repo, run, uuid, pid):
    proc = Path('/proc') / str(pid)
    try:
        args = [os.fsdecode(x) for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
        env = (proc / 'environ').read_bytes().split(b'\0')
        cwd = (proc / 'cwd').resolve(strict=True)
        return (cwd == repo and len(args) > 1 and (cwd / args[1]).resolve() == repo / 'train.py'
                and b'CUDA_VISIBLE_DEVICES=' + uuid.encode() in env
                and args[args.index('--stage') + 1] == 'finetune'
                and (cwd / args[args.index('--config') + 1]).resolve()
                == (run / 'repvgg_dino' / 'finetune.yml').resolve())
    except (FileNotFoundError, PermissionError, IndexError, ValueError, ProcessLookupError):
        return False


def signal_if_matching(repo, run, uuid, pid):
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        if matches(repo, run, uuid, pid):
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            return True
    except ProcessLookupError:
        pass
    finally:
        os.close(fd)
    return False


if __name__ == '__main__':
    # The distribution Python exposes pidfds even on systems where Conda's
    # Python was built against older Linux headers. This helper uses stdlib only.
    repo, run, uuid, pid = sys.argv[1:]
    print(int(signal_if_matching(Path(repo), Path(run), uuid, int(pid))))
