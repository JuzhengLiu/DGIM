"""Run all pretrains on one card before fine-tuning any arm on that card."""

import argparse
import hashlib
from pathlib import Path
import random
import sys

from filelock import FileLock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.config.paths import load_paths
from tools.run_v22 import (
    FullQueue, freeze, freeze_training_paths, isolated_paths, load_settings, manifest, spec, training_targets,
)
from tools.score_training_epochs import archive_digest
from tools.teacher_sweep import read_yaml, run_lock


class StageMajorQueue(FullQueue):
    def run_stages(self):
        completed = self.state["completed"]
        order = self.settings[f"gpu{self.gpu}"]
        for stage in ("pretrain", "finetune"):
            for name in order:
                key = f"{stage}/{name}"
                if key in completed:
                    continue
                arm = spec(self.settings, name, self.settings["batch"])
                parent = Path(completed[f"pretrain/{name}"]) if stage == "finetune" else None
                self.state.update(status="running", active=key)
                self.state["failures"].pop(key, None)
                self.save()
                try:
                    # stage() archives, scores and publishes the workbook before advancing each epoch.
                    checkpoint = self.stage(arm, "full", stage, parent)
                except (Exception, KeyboardInterrupt) as error:
                    self.state["status"] = "interrupted"
                    self.state["failures"][key] = f"{type(error).__name__}: {error}"
                    self.save()
                    raise
                completed[key] = str(checkpoint)
                self.save()
        self.state.update(status="complete", active=None)
        self.save()
        self.log("All four pretrains and four fine-tunes, including per-epoch evaluations, are complete.")


def prepare_protocol(root, paths, config=None, verify_pairs=None):
    """Store the exact same settings, dataset and test archive identity for both cards."""
    with FileLock(str(root / ".protocol.lock")):
        snapshot = root / "protocol.yml"
        previous = read_yaml(snapshot) if snapshot.exists() else {}
        if config is None and previous:
            settings = previous["settings"]
        else:
            settings = load_settings(paths, config or REPO / "configs/v26_full.yml")
        if verify_pairs is None:
            verify_pairs = previous.get("verify_pairs")
        targets = training_targets(paths["train_data_root"])
        if verify_pairs is not None:
            if not 0 < verify_pairs <= len(targets):
                raise ValueError(f"--verify-pairs must be between 1 and {len(targets)}")
            targets = sorted(random.Random(settings["seed"]).sample(targets, verify_pairs))
        selected = manifest(targets)
        freeze(root / "train.yml", selected)
        freeze(snapshot, {
            "settings": settings,
            "verify_pairs": verify_pairs,
            "train_data_root": paths["train_data_root"],
            "train_pairs": selected["selected"],
            "train_sha256": selected["selection_sha256"],
            "test_zip": paths["ablation_test_zip"],
            "test_sha256": archive_digest(Path(paths["ablation_test_zip"])),
        })
    return settings, selected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True, choices=(0, 1))
    cli.add_argument("--run-dir", required=True, type=Path, help="Shared root for both GPU lanes")
    cli.add_argument("--paths", type=Path, help="Machine-specific path YML")
    cli.add_argument("--config", type=Path, help="Override configs/v26_full.yml in a new study")
    cli.add_argument("--verify-pairs", type=int, help="Use a deterministic subset for a separate smoke run")
    args = cli.parse_args()
    root = args.run_dir.resolve()
    lane = root / f"gpu{args.gpu}"
    lane.mkdir(parents=True, exist_ok=True)
    with run_lock(lane / ".queue.lock"):
        paths = load_paths(args.paths)
        settings, selected = prepare_protocol(root, paths, args.config, args.verify_pairs)
        key = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        paths = isolated_paths(paths, root, Path(paths["checkpoint_dir"]) / "v26" / key)
        freeze_training_paths(lane / "paths.yml", paths)
        queue = StageMajorQueue(lane, args.gpu, paths, settings, [])
        queue.log(f"{selected['selected']} training pairs ({selected['selection_sha256']}); "
                  f"batch {settings['batch']}, seed {settings['seed']}, stages {settings['full']}, "
                  f"order {settings[f'gpu{args.gpu}']}")
        queue.run_stages()


if __name__ == "__main__":
    main()
