#!/usr/bin/env bash
# Run inside the activated environment. DGIM_PATHS_CONFIG can select a path YML.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

log_root=$(python -c 'from src.config.paths import load_paths; print(load_paths()["log_dir"])')
mkdir -p "$log_root"
run_dir=$(mktemp -d "$log_root/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
run_name=$(basename "$run_dir")
exec > >(tee "$run_dir/train.txt") 2>&1

printf 'Training log: %s/train.txt\n' "$run_dir"
common=(--accelerator gpu --devices 1 --num-nodes 1 --fresh --run-name "$run_name")
printf '[%s] Starting pretraining\n' "$(date -Is)"
python train.py --stage pretrain "${common[@]}" --write-checkpoint-path "$run_dir/pretrain-checkpoint.txt"
pretrained=$(cat "$run_dir/pretrain-checkpoint.txt")
printf '[%s] Starting finetuning from %s\n' "$(date -Is)" "$pretrained"
python train.py --stage finetune "${common[@]}" --pretrained "$pretrained" \
    --write-checkpoint-path "$run_dir/finetune-checkpoint.txt"
printf '[%s] Training complete: %s\n' "$(date -Is)" "$(cat "$run_dir/finetune-checkpoint.txt")"
