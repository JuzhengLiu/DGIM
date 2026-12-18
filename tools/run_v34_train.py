"""D13 F6 study. Train only the missing ablations, sweep endpoints and 256 model.

Example (repeat a command to resume from its last complete epoch):
  python tools/run_v34_train.py --gpu 0 --run-dir RUN --arms W01 P08
  python tools/run_v34_train.py --gpu 1 --run-dir RUN --arms W02 P40
  python tools/run_v34_train.py --gpu 0 --run-dir RUN --arms Z256
Use a separate --run-dir and --smoke-pairs 8 to validate the same handoffs.
"""

import argparse
import hashlib
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.config.paths import load_paths
from tools.board_budget import run_limited
from tools.run_v22 import freeze, freeze_training_paths, isolated_paths, spec, stage_config
from tools.run_v26 import prepare_protocol
from tools.run_v30 import FineStudyQueue
from tools.teacher_sweep import read_yaml, run_lock, write_yaml


def build_config(settings, arm, lane, stage, epochs):
    cfg = stage_config(settings, arm, lane, stage, epochs)
    name = arm["name"]
    options = settings["arms"][name]
    cfg["DATASET"]["MGDPT_IMG_RESIZE"] = options["size"]
    cfg["DGIM"]["FINE"] = {"NO_GRAD_MATCH": options["no_grad"]}
    if stage == "finetune":
        cfg["DGIM"]["FINE_STUDY"] = {
            **settings["fine_study"], "MODE": name, **options.get("study", {})}
    return cfg


class StudyQueue(FineStudyQueue):
    enforce_board_limit = True

    def stage_config(self, arm, stage, end):
        return build_config(self.settings, arm, self.root.name, stage, end)

    def prepare_cache(self, arm):
        cache = Path(self.paths["teacher_cache_dir"])
        manifest = cache / "manifest.yml"
        if manifest.exists() and read_yaml(manifest)["complete"]:
            return
        cfg = self.root / "cache_config.yml"
        write_yaml(cfg, self.stage_config(arm, "pretrain", self.settings["full"]["pretrain"]))
        self.log(f"Preparing clean ConvNeXt-Large stride-8 features in {cache}")
        command = [sys.executable, "-u", "prepare_teacher_cache.py", "--config", str(cfg),
                   "--paths", str(self.root / "paths.yml"), "--selected-only"]
        with (self.root / "cache.txt").open("ab") as stream:
            peak = run_limited(command, REPO, self.env, stream, self.gpu, self.settings["board_limit_gb"])
        self.log(f"Cache complete, board peak {peak:.3f} GB")

    def finetune(self, name):
        if name != "Z256":
            return super().finetune(name)
        # The 256 arm runs in its own lane with a distinct training manifest,
        # cache and checkpoint namespace. No historical 512 parent is loaded.
        arm = spec(self.settings, name, self.settings["arms"][name]["batch"])
        self.prepare_cache(arm)
        parent = self.stage(arm, "full", "pretrain")
        self.state["completed"]["pretrain/Z256"] = str(parent)
        self.save()
        return self.stage(arm, "full", "finetune", parent)

    def after_epoch(self, arm, tier, stage, epoch, checkpoint):
        if stage == "finetune" and epoch == self.settings["report_epoch"]:
            freeze(self.root / arm["name"] / "fixed_f6.yml", {
                "epoch": epoch, "checkpoint": str(checkpoint),
                "metrics": str(self.root / arm["name"] / "metrics" / f"finetune-e{epoch:03d}.json"),
            })


def run(args, names, size):
    root = args.run_dir.resolve()
    if size == 256:
        root /= "size256"
    lane = root / f"gpu{args.gpu}"
    lane.mkdir(parents=True, exist_ok=True)
    with run_lock(lane / ".queue.lock"):
        paths = load_paths(args.paths)
        settings, selected = prepare_protocol(root, paths, args.config, args.smoke_pairs)
        if read_yaml(root / "protocol.yml")["verify_pairs"] != args.smoke_pairs:
            raise ValueError("Use separate run directories for smoke checks and full training.")
        if args.smoke_pairs:
            settings["full"] = {"pretrain": 1, "finetune": 1}
        jobs = min(len(names), args.jobs)
        if jobs > 1:
            settings["trainer"]["CUDA_MEMORY_FRACTION"] = settings["parallel_memory_fraction"]
        groups = [names[i:i+jobs] for i in range(0, len(names), jobs)]
        settings[lane.name] = groups
        key = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        paths = isolated_paths(paths, root, Path(paths["checkpoint_dir"]) / "v34" / key)
        if size == 256:
            paths["teacher_cache_dir"] = str(root / "teacher_cache")
        freeze_training_paths(lane / "paths.yml", paths)
        for name in names:
            freeze(root / f"schedule_{name}.yml", {
                "lane": lane.name, "size": size, "epochs": settings["full"],
                "cuda_fraction": settings["trainer"]["CUDA_MEMORY_FRACTION"]})
        queue = StudyQueue(lane, args.gpu, paths, settings, [])
        queue.env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                         PYTHONHASHSEED=str(settings["seed"]), CUBLAS_WORKSPACE_CONFIG=":4096:8")
        queue.log(f"{size} px, {selected['selected']} training pairs, {selected['selection_sha256']}, "
                  f"seed {settings['seed']}, stages {settings['full']}, groups {groups}")
        queue.run_stages()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True, choices=(0, 1))
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--arms", nargs="+", required=True)
    cli.add_argument("--jobs", type=int, choices=(1, 2), default=1, help="Concurrent 512 arms on this card")
    cli.add_argument("--smoke-pairs", type=int, help="Train one epoch per stage on a separate subset")
    cli.add_argument("--paths", type=Path)
    cli.add_argument("--config", type=Path, default=REPO / "configs/v34_train.yml")
    args = cli.parse_args()
    options = read_yaml(args.config)["arms"]
    if len(args.arms) != len(set(args.arms)) or set(args.arms) - set(options):
        cli.error(f"Select distinct arms from {list(options)}.")
    for size in (512, 256):
        names = [name for name in args.arms if options[name]["size"] == size]
        if names:
            run(args, names, size)


if __name__ == "__main__":
    main()
