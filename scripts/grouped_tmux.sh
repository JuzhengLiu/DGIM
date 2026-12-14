#!/usr/bin/env bash
# Start or reconnect the two GPU queues with a single shared study directory.
set -euo pipefail

version=$1
shift
if [[ ${1:-} == --worker ]]; then
    shift
    python_bin=$1 gpu=$2 study=$3
    shift 3
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 PYTHONHASHSEED=66
    if [[ -z ${DGIM_PATHS_CONFIG:-} ]]; then
        unset DGIM_PATHS_CONFIG
    fi
    "$python_bin" -u "tools/run_${version}.py" --gpu "$gpu" --run-dir "$study" "$@" 2>&1 |
        tee -a "$study/gpu$gpu/tmux.txt"
    exit
fi

if [[ $# -lt 1 ]]; then
    printf 'Usage: bash scripts/start_%s_tmux.sh <study-directory> [--paths FILE] [--config FILE] [--verify-pairs N]\n' "$version" >&2
    exit 2
fi
study=$(realpath -m -- "$1")
shift
script=$(realpath -- "$0")
repo=$(dirname "$(dirname "$script")")
python_bin=$(python -c 'import sys; print(sys.executable)')
session=xipipei
mkdir -p -- "$study/gpu0" "$study/gpu1"
if ! tmux has-session -t "=$session" 2>/dev/null; then
    tmux new-session -d -s "$session" -n shell -c "$repo" || tmux has-session -t "=$session"
fi
for gpu in 0 1; do
    window=$version-gpu$gpu
    if tmux list-windows -t "=$session" -F '#{window_name}' | grep -Fxq -- "$window"; then
        running=$(tmux show-options -wqv -t "=$session:=$window" "@dgim_${version}_study")
        if [[ $running != "$study" ]]; then
            printf '%s:%s is already in use by %s\n' "$session" "$window" "$running" >&2
            exit 1
        fi
        printf '%s:%s is running %s\n' "$session" "$window" "$study"
        continue
    fi
    id=$(tmux new-window -d -P -F '#{window_id}' -t "$session:" -n "$window" -c "$repo" \
        env "PATH=$PATH" "DGIM_PATHS_CONFIG=${DGIM_PATHS_CONFIG:-}" \
        bash "$script" "$version" --worker "$python_bin" "$gpu" "$study" "$@")
    tmux set-option -w -t "$id" "@dgim_${version}_study" "$study"
    printf 'Started %s:%s. Log: %s/gpu%s/tmux.txt\n' "$session" "$window" "$study" "$gpu"
done
