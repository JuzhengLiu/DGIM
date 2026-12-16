"""Run the two full-data DGIM experiments assigned to one physical GPU."""

import argparse
import hashlib
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from src.datasets.bit_pairs import enumerate_training_pairs
from tools.paired_experiments import Queue, make_arm_config
from tools.teacher_sweep import read_yaml, run_lock, write_yaml


def load_settings(paths, config=None, snapshot=None):
    if config is None and snapshot is not None and snapshot.exists():
        settings = read_yaml(snapshot)
        del settings["gpu"]  # freeze compares the physical card against the original snapshot.
        return settings
    settings = read_yaml(config or paths["v22_experiments_config"])
    base = read_yaml(paths["repvgg_ablation_config"])
    settings["trainer"] = {**base["TRAINER"], **settings["trainer"]}
    for stage in ("pretrain", "finetune"):
        settings[stage] = {**base[stage], **settings.get(stage, {})}
    return settings


def spec(settings, name, batch):
    arm = settings["arms"][name]
    teacher = ({"ENABLED": True, **settings["teacher"]} if arm["teacher"]
               else {"ENABLED": False, "WEIGHT": 0.0})
    return dict(name=name, backbone=arm["backbone"], teacher=teacher, batch=batch)


def stage_config(settings, arm, run_name, stage, epochs):
    config = make_arm_config(settings, arm, run_name, stage, epochs)
    config["DATASET"].update(settings["dataset"])
    return config


def training_targets(data_root):
    return sorted(Path(p["image1_path"]).relative_to(data_root).as_posix()
                  for p in enumerate_training_pairs(data_root))


def manifest(targets):
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("Expected a nonempty list of unique BIT image pairs")
    checksum = hashlib.sha256("\n".join(targets).encode()).hexdigest()
    return dict(selected=len(targets), selection_sha256=checksum, targets=targets)


def isolated_paths(paths, root, checkpoint_root):
    return {**paths, "train_pairs_manifest": str(root / "train.yml"),
            "checkpoint_dir": str(checkpoint_root), "log_dir": str(root / "logs"),
            "pretrain_init_checkpoint": None, "finetune_init_checkpoint": None,
            "pretrain_resume_checkpoint": None, "finetune_resume_checkpoint": None}


def freeze(path, value):
    if path.exists():
        if read_yaml(path) != value:
            raise ValueError(f"Run identity changed at {path}. Select a new --run-dir.")
    else:
        write_yaml(path, value)


def freeze_training_paths(path, paths):
    # These two offline extractor paths were added after v22. Training reads the cache.
    # Preserve old snapshots verbatim, and still compare every path they recorded.
    if path.exists():
        recorded = read_yaml(path)['paths']
        unrecorded = {'vith_source_dir', 'vith_checkpoint', 'v30_lsnet_pretrain_dir'} - recorded.keys()
        paths = {key: value for key, value in paths.items() if key not in unrecorded}
    freeze(path, {'paths': paths})


class FullQueue(Queue):
    enforce_board_limit = False

    def stage_config(self, arm, stage, end):
        return stage_config(self.settings, arm, self.root.name, stage, end)

    def run_full(self, names, batch):
        self.state["status"] = "running"
        self.save()
        for name in names:
            if name in self.state["completed"]:
                continue
            arm = spec(self.settings, name, batch)
            self.state["active"] = name
            self.state["failures"].pop(name, None)
            self.save()
            try:
                parent = self.stage(arm, "full", "pretrain")
                final = self.stage(arm, "full", "finetune", parent)
            except Exception as error:
                self.state["status"] = "interrupted"
                self.state["failures"][name] = str(error)
                self.save()
                raise
            self.state["completed"][name] = dict(pretrain=str(parent), finetune=str(final),
                                                 completed=time.time())
            self.save()
        self.state.update(status="complete", active=None)
        self.save()
        self.log("All four stages and their per-epoch public test scores are complete.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True, choices=(0, 1))
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--paths", type=Path)
    cli.add_argument("--config", type=Path)
    cli.add_argument("--batch", type=int)
    cli.add_argument("--seed", type=int)
    args = cli.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root / ".queue.lock"):
        paths = load_paths(args.paths)
        snapshot = root / "experiments.yml"
        settings = load_settings(paths, args.config, snapshot)
        if args.seed is not None:
            settings["seed"] = args.seed
        device = settings[f"gpu{args.gpu}"]
        batch = device["batch"] if args.batch is None else args.batch
        if batch < 1:
            cli.error("--batch must be positive")
        device["batch"] = batch
        freeze(snapshot, {"gpu": args.gpu, **settings})
        key = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        paths = isolated_paths(paths, root, Path(paths["checkpoint_dir"]) / "v22" / key)
        freeze_training_paths(root / "paths.yml", paths)
        data = manifest(training_targets(paths["train_data_root"]))
        freeze(root / "train.yml", data)
        queue = FullQueue(root, args.gpu, paths, settings, [])
        queue.log(f"Full BIT {data['selected']} pairs; seed {settings['seed']}, batch {batch}, "
                  f"advisory board target {settings['board_limit_gb']} GB; order {device['order']}")
        queue.run_full(device["order"], batch)


if __name__ == "__main__":
    main()
