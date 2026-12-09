#!/usr/bin/env bash
# From an activated ljz environment: bash scripts/start_v22_tmux.sh 0 RUN_DIR [--batch N] [--seed N]
set -euo pipefail

if [[ ${1:-} == --worker ]]; then
    shift
    python_bin=$1 gpu=$2 run_dir=$3 paths_config=$4
    shift 4
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 PYTHONHASHSEED=66
    if [[ -n $paths_config ]]; then
        export DGIM_PATHS_CONFIG="$paths_config"
    else
        unset DGIM_PATHS_CONFIG
    fi
    {
        printf '[%s] GPU %s, python %s, OMP=4 MKL=4 OpenBLAS=1\n' "$(date -Is)" "$gpu" "$python_bin"
        "$python_bin" -u tools/run_v22.py --gpu "$gpu" --run-dir "$run_dir" "$@"
    } 2>&1 | tee -a "$run_dir/tmux.txt"
    exit
fi

if [[ $# -lt 2 || ! $1 =~ ^[01]$ ]]; then
    printf 'Usage: bash %s <0|1> <run-dir> [--batch B] [--seed S]\n' "$0" >&2
    exit 2
fi
gpu=$1
run_dir=$(realpath -m -- "$2")
shift 2
script=$(realpath -- "$0")
repo=$(dirname "$(dirname "$script")")
python_bin=$(python -c 'import sys; print(sys.executable)')
session=xipipei
window=v22-full$gpu
mkdir -p -- "$run_dir"

# Both launchers can arrive before the shared tmux session exists.
if ! tmux has-session -t "=$session" 2>/dev/null; then
    tmux new-session -d -s "$session" -n shell -c "$repo" || tmux has-session -t "=$session"
fi
if tmux list-windows -t "=$session" -F '#{window_name}' | grep -Fxq -- "$window"; then
    printf 'Window %s:%s already exists. Open it with tmux select-window -t %s:%s\n' \
        "$session" "$window" "$session" "$window" >&2
    exit 1
fi

# Multiple argv entries make tmux exec the command directly and preserve paths containing spaces.
tmux new-window -d -t "$session:" -n "$window" -c "$repo" \
    env "PATH=$PATH" bash "$script" --worker "$python_bin" "$gpu" "$run_dir" "${DGIM_PATHS_CONFIG:-}" "$@"
printf 'Started %s:%s\nLog: %s/tmux.txt\n' "$session" "$window" "$run_dir"
