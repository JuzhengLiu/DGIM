#!/usr/bin/env bash
# bash tools/train_25_30.sh [checkpoint from the pretraining run to continue]
set -euo pipefail
shopt -s nullglob
if (( $# > 1 )); then
    echo "Usage: bash tools/train_25_30.sh [pretrain.ckpt]" >&2
    exit 2
fi
resume=()
if (( $# )); then resume=(--resume "$(realpath -e -- "$1")"); fi
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID

gpu0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
log_root=$(python -c 'from src.config.paths import load_paths; print(load_paths()["log_dir"])')
mkdir -p "$log_root"
run_dir=$(mktemp -d "$log_root/run_25_30_$(date +%Y%m%d_%H%M%S)_XXXXXX")
run_name=$(basename "$run_dir")
exec > >(tee "$run_dir/train.txt") 2>&1
printf 'Logs: %s\nGPU 0: %s\nGPU 1: %s\n' "$run_dir" "$gpu0" "$gpu1"

# Track the actual single-GPU Python processes, including both parallel jobs.
declare -A pids=()
wait_stage() {
    local stage=$1 status=0
    wait "${pids[$stage]}" || status=$?
    unset 'pids[$stage]'
    printf '%s\n' "$status" > "$run_dir/$stage.exit"
    printf '[%s] %s exit %s\n' "$(date -Is)" "$stage" "$status"
    return "$status"
}
stop_training() {
    local code=$1 pid stage
    trap '' INT TERM HUP
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for stage in "${!pids[@]}"; do wait_stage "$stage" || true; done
    exit "$code"
}
trap 'stop_training 130' INT
trap 'stop_training 143' TERM
trap 'stop_training 129' HUP

common=(--accelerator gpu --devices 1 --num-nodes 1)
if (( ${#resume[@]} == 0 )); then resume=(--fresh --run-name "$run_name"); fi
CUDA_VISIBLE_DEVICES="$gpu0" python train.py --stage pretrain "${common[@]}" "${resume[@]}" \
    --save-every-n-epochs 1 --write-checkpoint-path "$run_dir/pretrain-checkpoint.txt" \
    > >(tee "$run_dir/pretrain.txt") 2>&1 &
pids[pretrain]=$!
wait_stage pretrain

checkpoint_dir=$(dirname "$(cat "$run_dir/pretrain-checkpoint.txt")")
epoch_archive() {
    local padded
    printf -v padded '%03d' "$1"
    local files=("$checkpoint_dir"/epoch="$padded"-step=*.ckpt)
    if (( ${#files[@]} != 1 )); then
        printf 'Expected one epoch %s archive in %s; found %s.\n' "$1" "$checkpoint_dir" "${#files[@]}" >&2
        return 1
    fi
    printf '%s\n' "${files[0]}"
}
source25=$(epoch_archive 25)
source30=$(epoch_archive 30)

start_finetune() {
    local epoch=$1 card=$2 uuid=$3 source=$4
    local stage="finetune_from_$epoch"
    printf '[%s] %s on GPU %s from %s\n' "$(date -Is)" "$stage" "$card" "$source"
    CUDA_VISIBLE_DEVICES="$uuid" python train.py --stage finetune "${common[@]}" --fresh \
        --pretrained "$source" --run-name "${run_name}_from$epoch" \
        --write-checkpoint-path "$run_dir/$stage-checkpoint.txt" > >(tee "$run_dir/$stage.txt") 2>&1 &
    pids[$stage]=$!
}
start_finetune 25 0 "$gpu0" "$source25"
start_finetune 30 1 "$gpu1" "$source30"
status=0
wait_stage finetune_from_25 || status=$?
wait_stage finetune_from_30 || status=$?
exit "$status"
