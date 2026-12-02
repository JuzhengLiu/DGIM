"""Start an epoch-9 fine-tune and an independent teacher-guided pretrain in tmux."""

import fcntl
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths


SESSION = "xipipei"
WINDOW = "ft9-pre015"
PANE_COMMAND = """
log=$1
status=$2
shift 2
exec > >(tee "$log") 2>&1
trap 'echo "$?" > "$status"' EXIT
echo "GPU: $CUDA_VISIBLE_DEVICES"
printf 'Command: '; printf '%q ' "$@"; printf '\\n'
"$@"
"""


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def save_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def pane_command(stage, gpu, run_dir, paths, settings):
    config = read_yaml(paths[f"{stage}_config"])
    config["TRAINER"].update(settings["TRAINER"])
    if stage == "pretrain":
        config["TEACHER"].update(settings["TEACHER"])
    stage_file = run_dir / f"{stage}.yml"
    save_yaml(stage_file, config)
    return [
        "env", f"CUDA_VISIBLE_DEVICES={gpu}", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "PYTHONUNBUFFERED=1", f"PATH={os.environ['PATH']}",
        "bash", "-c", PANE_COMMAND, stage, str(run_dir / f"{stage}.txt"),
        str(run_dir / f"{stage}.exit"), sys.executable, "train.py",
        "--stage", stage, "--config", str(stage_file), "--paths", str(run_dir / "paths.yml"),
        "--accelerator", "gpu", "--devices", "1", "--num-nodes", "1",
        "--fresh", "--run-name", run_dir.name,
        "--write-checkpoint-path", str(run_dir / f"{stage}-checkpoint.txt"),
    ]


def launch(paths, log_root):
    session = f"={SESSION}"
    exists = subprocess.run(["tmux", "has-session", "-t", session], stderr=subprocess.DEVNULL).returncode == 0
    if exists:
        windows = subprocess.check_output(
            ["tmux", "list-windows", "-t", session, "-F", "#{window_name}"], text=True
        ).splitlines()
        if WINDOW in windows:
            raise SystemExit(f"The experiment window already exists: {SESSION}:{WINDOW}")

    source = Path(paths["finetune_epoch9_checkpoint"]).resolve(strict=True)
    settings = read_yaml(paths["parallel_train_config"])
    gpus = [subprocess.check_output(
        ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip() for index in (0, 1)]
    run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("ft9_pre015_%Y%m%d_%H%M%S_"), dir=log_root))
    paths.update(pretrain_init_checkpoint=None, finetune_init_checkpoint=str(source),
                 pretrain_resume_checkpoint=None, finetune_resume_checkpoint=None)
    save_yaml(run_dir / "paths.yml", {"paths": paths})
    finetune = pane_command("finetune", gpus[0], run_dir, paths, settings)
    pretrain = pane_command("pretrain", gpus[1], run_dir, paths, settings)

    if exists:
        create_window = ["tmux", "new-window", "-d", "-t", f"{session}:"]
    else:
        create_window = ["tmux", "new-session", "-d", "-s", SESSION]
    # Reserve the layout first. Training starts after tmux has room for both panes.
    layout = subprocess.check_output(
        [*create_window, "-P", "-F", "#{pane_id}", "-n", WINDOW, "-c", str(REPO), "sleep", "infinity"],
        text=True,
    ).strip()
    try:
        subprocess.run(["tmux", "split-window", "-d", "-t", layout, "-c", str(REPO), *pretrain], check=True)
        subprocess.run(["tmux", "respawn-pane", "-k", "-t", layout, "-c", str(REPO), *finetune], check=True)
    except subprocess.CalledProcessError:
        subprocess.run(["tmux", "kill-window", "-t", layout], check=False)
        raise
    print(f"GPU 0: fine-tune from {source}\nGPU 1: pretrain from scratch\nLogs: {run_dir}")
    print(f"View: tmux attach -t {SESSION}:{WINDOW}")


if __name__ == "__main__":
    paths = load_paths()
    log_root = Path(paths["log_dir"])
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / ".ft9-pre015.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launch(paths, log_root)
