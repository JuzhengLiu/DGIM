#!/usr/bin/env bash
# bash tools/smoke/start_smoke.sh /path/to/smoke-runs GPU_INDEX [smoke|pilot]
# Set AUTHOR_CHECKPOINT to optionally score the released DGIM-512 matcher.
set -euo pipefail
if [[ ${1:-} != --worker ]]; then
    script=$(realpath "$0")
    repo=$(realpath "$(dirname "$script")/../..")
    runs=${1:?output directory outside the checkout required}
    gpu=${2:?physical GPU index or GPU UUID required}
    profile=${3:-smoke}
    case "$profile" in smoke|pilot) ;; *) printf 'Choose smoke or pilot.\n' >&2; exit 2 ;; esac
    author=${AUTHOR_CHECKPOINT:-}
    if [[ -n $author ]]; then author=$(realpath -e "$author"); fi
    conda_bin=${CONDA_EXE:-$(type -P conda)}
    if [[ ! -x "$conda_bin" ]]; then
        printf 'Set CONDA_EXE to the conda executable that owns ljz.\n' >&2
        exit 1
    fi
    mkdir -p "$runs"
    job=$(mktemp -d "$(realpath "$runs")/${profile}_XXXXXXXX")
    session="dgim_$(basename "$job")"
    # Pass these explicitly since an existing tmux server has its own environment.
    tmux new-session -d -s "$session" bash "$script" --worker "$repo" "$job" "$gpu" "$conda_bin" "$author" "${DGIM_PATHS_CONFIG:-}" "$profile" \
        \; set-option -w -t "$session:" remain-on-exit on
    printf 'session=%s\nlog=%s/session.log\nstatus=%s/status\n' "$session" "$job" "$job"
    exit
fi
shift
repo=$1 job=$2 gpu=$3 conda_bin=$4 author=$5 profile=$7
exec > >(tee -a "$job/session.log") 2>&1
printf 'running\n' > "$job/status"
trap 'rc=$?; printf "exit=%s\n" "$rc" > "$job/status"; date -Is' EXIT
cd "$repo"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n ${6:-} ]]; then export DGIM_PATHS_CONFIG="$6"; else unset DGIM_PATHS_CONFIG; fi
helper="$(dirname "$(realpath "$0")")/prepare_and_score.py"
data="$job/test"
run() {
    printf '\n[%s] ' "$(date -Is)"
    printf '%q ' "$@"
    printf '\n'
    "$conda_bin" run --no-capture-output -n ljz "$@"
}
printf 'DGIM version %s\n' "$(cat VERSION)"
if [[ -e .git ]]; then git rev-parse HEAD; fi
nvidia-smi --query-gpu=index,name,memory.free,driver_version --format=csv
run python -c 'import sys,torch,torchvision,cv2,pytorch_lightning as pl; print(sys.executable, torch.__version__, torchvision.__version__, torch.version.cuda, pl.__version__, cv2.__version__); print(torch.cuda.get_device_name(), torch.ones(4, device="cuda").sum().item()); assert hasattr(cv2.ximgproc, "guidedFilter")'
run python -m unittest discover -s tests -p 'test_*.py'
run python "$helper" prepare --out "$data" --profile "$profile"
run python prepare_teacher_cache.py --paths "$data/paths.yml"
# Compare the new route with RepVGG on the same split, budget and seed.
for experiment in repvit_dino repvgg; do
    options=()
    if [[ $experiment == repvgg ]]; then options=(--backbone repvgg --no-teacher); fi
    opts=(--paths "$data/paths.yml" --exp-name "$experiment")
    run python train.py --stage pretrain "${opts[@]}" "${options[@]}"
    stage1="$data/checkpoints/$experiment/pretrain/$profile/last.ckpt"
    run python train.py --stage finetune --pretrained "$stage1" "${opts[@]}" "${options[@]}"
    stage2="$data/checkpoints/$experiment/finetune/$profile/last.ckpt"
    run python "$helper" score --out "$data" --label "$experiment" --checkpoint "$stage2" --trained-here
done
if [[ -n $author ]]; then
    printf '\nScoring released DGIM weights. Their original training budget differs from the two smoke runs.\n'
    run python "$helper" score --out "$data" --label author_dgim --checkpoint "$author"
fi
