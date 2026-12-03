"""Launch the RepVGG and RepVGG + DINOv3 experiments in a two-pane tmux window."""

import fcntl
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from tools.train_parallel import SESSION, read_yaml, save_yaml


WINDOW = "repvgg-ablation"
ARM_SCRIPT = r"""
set -euo pipefail
shopt -s nullglob
arm_dir=$1
python=$2
epoch=$3
arm=$4
exec > >(tee "$arm_dir/train.txt") 2>&1
status="$arm_dir/train.exit"
trap 'echo "$?" > "$status"' EXIT
printf 'GPU %s | %s\n' "$CUDA_VISIBLE_DEVICES" "$arm_dir"
common=(--paths "$arm_dir/../paths.yml" --fresh)
"$python" train.py --stage pretrain --config "$arm_dir/pretrain.yml" "${common[@]}" \
  --write-checkpoint-path "$arm_dir/pretrain-checkpoint.txt"
checkpoint_dir=$(dirname "$(cat "$arm_dir/pretrain-checkpoint.txt")")
printf -v padded '%03d' "$epoch"
matches=("$checkpoint_dir"/epoch="$padded"-step=*.ckpt)
if (( ${#matches[@]} != 1 )); then
  echo "Expected one completed pretraining epoch $epoch in $checkpoint_dir" >&2
  exit 1
fi
printf 'Starting fine-tuning from %s\n' "${matches[0]}"
"$python" train.py --stage finetune --config "$arm_dir/finetune.yml" "${common[@]}" \
  --pretrained "${matches[0]}" --write-checkpoint-path "$arm_dir/finetune-checkpoint.txt"
echo 0 > "$status"
status="$arm_dir/score.exit"
"$python" tools/score_repvgg_ablation.py --run-dir "$(dirname "$arm_dir")" --arm "$arm" \
  --pretrain-checkpoint "${matches[0]}" --finetune-checkpoint "$(cat "$arm_dir/finetune-checkpoint.txt")"
"""


def prepare_arm(run_dir, settings, experiment, gpu_index):
    arm = run_dir / experiment
    arm.mkdir()
    for stage in ("pretrain", "finetune"):
        trainer = {**settings["TRAINER"], **settings[stage],
                   "STAGE": stage, "EXP_NAME": experiment, "RUN_NAME": run_dir.name}
        teacher = dict(settings["TEACHER"])
        if experiment == "repvgg" or stage == "finetune":
            teacher["ENABLED"] = False
        config = {
            "DGIM": {"BACKBONE_TYPE": "RepVGG"},
            "DATASET": {"MGDPT_IMG_RESIZE": 512},
            "TRAINER": trainer,
            "TEACHER": teacher,
        }
        save_yaml(arm / f"{stage}.yml", config)
        if stage == "pretrain":
            pretrain_epochs = trainer["MAX_EPOCHS"]
    gpu = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu_index), "--query-gpu=uuid", "--format=csv,noheader",
    ], text=True).strip()
    return [
        "env", f"CUDA_VISIBLE_DEVICES={gpu}", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "PYTHONUNBUFFERED=1", f"PATH={os.environ['PATH']}",
        "bash", "-c", ARM_SCRIPT, experiment, str(arm), sys.executable, str(pretrain_epochs),
        "baseline" if experiment == "repvgg" else "dino",
    ]


def launch(paths, log_root):
    session = f"={SESSION}"
    exists = subprocess.run(["tmux", "has-session", "-t", session], stderr=subprocess.DEVNULL).returncode == 0
    if exists:
        windows = subprocess.check_output(
            ["tmux", "list-windows", "-t", session, "-F", "#{window_name}"], text=True,
        ).splitlines()
        if WINDOW in windows:
            raise SystemExit(f"Experiment window already exists: {SESSION}:{WINDOW}")
        create = ["tmux", "new-window", "-d", "-t", f"{session}:"]
    else:
        create = ["tmux", "new-session", "-d", "-s", SESSION]

    run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("repvgg_ablation_%Y%m%d_%H%M%S_"), dir=log_root))
    paths.update(pretrain_init_checkpoint=None, pretrain_resume_checkpoint=None,
                 finetune_init_checkpoint=None, finetune_resume_checkpoint=None)
    save_yaml(run_dir / "paths.yml", {"paths": paths})
    settings = read_yaml(paths["repvgg_ablation_config"])
    baseline = prepare_arm(run_dir, settings, "repvgg", 0)
    guided = prepare_arm(run_dir, settings, "repvgg_dino", 1)
    # Reserve a window before starting the two independent stage sequences.
    pane = subprocess.check_output([
        *create, "-P", "-F", "#{pane_id}", "-n", WINDOW, "-c", str(REPO), "sleep", "infinity",
    ], text=True).strip()
    try:
        subprocess.run(["tmux", "split-window", "-d", "-t", pane, "-c", str(REPO), *guided], check=True)
        subprocess.run(["tmux", "respawn-pane", "-k", "-t", pane, "-c", str(REPO), *baseline], check=True)
    except subprocess.CalledProcessError:
        subprocess.run(["tmux", "kill-window", "-t", pane], check=False)
        raise
    print(f"GPU 0: RepVGG | GPU 1: RepVGG + DINOv3\nLogs and stage configs: {run_dir}")
    print(f"View: tmux attach -t {SESSION}:{WINDOW}")


if __name__ == "__main__":
    paths = load_paths()
    log_root = Path(paths["log_dir"])
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / ".repvgg-ablation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launch(paths, log_root)
