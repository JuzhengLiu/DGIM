"""Run DGIM gradient controls in groups, completing pretraining before fine-tuning."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.config.paths import load_paths
from tools.run_v22 import FullQueue, freeze_training_paths, isolated_paths, spec, stage_config
from tools.run_v26 import prepare_protocol
from tools.teacher_sweep import run_lock


def build_stage_config(settings, name, stage, epochs):
    """Use identical model, data, batch and gradient flags for probes and full training."""
    options = settings["arms"][name]
    arm = spec(settings, name, options["batch"])
    lane, group = next((key, group) for key in ("gpu0", "gpu1") for group in settings[key] if name in group)
    config = stage_config(settings, arm, lane, stage, epochs)
    if len(group) > 1:
        config["TRAINER"]["CUDA_MEMORY_FRACTION"] = settings["parallel_memory_fraction"]
    config["DGIM"]["FINE"] = {"NO_GRAD_MATCH": options["no_grad"]}
    return config


class GroupedQueue(FullQueue):
    def stage_config(self, arm, stage, end):
        return build_stage_config(self.settings, arm["name"], stage, end)

    def before_finetune(self):
        """v28 lanes advance independently. Cross-card studies can synchronize here."""

    def run_group(self, stage, group):
        completed = self.state["completed"]
        pending = [name for name in group if f"{stage}/{name}" not in completed]
        if not pending:
            return
        active = [f"{stage}/{name}" for name in pending]
        self.state.update(status="running", active=active)
        for key in active:
            self.state["failures"].pop(key, None)
        self.save()

        # Each stage launches its own train.py subprocess per epoch. The queue's
        # main thread alone updates state, and the existing GPU lock serializes scoring.
        failure = None
        with ThreadPoolExecutor(max_workers=len(pending)) as pool:
            jobs = {}
            for name in pending:
                arm = spec(self.settings, name, self.settings["arms"][name]["batch"])
                parent = Path(completed[f"pretrain/{name}"]) if stage == "finetune" else None
                jobs[pool.submit(self.stage, arm, "full", stage, parent)] = f"{stage}/{name}"
            for job in as_completed(jobs):
                key = jobs[job]
                active.remove(key)
                try:
                    completed[key] = str(job.result())
                except Exception as error:
                    self.state["failures"][key] = f"{type(error).__name__}: {error}"
                    failure = failure or error
                self.save()
        if failure:
            raise failure

    def run_stages(self):
        try:
            for stage in ("pretrain", "finetune"):
                if stage == "finetune":
                    self.before_finetune()
                for group in self.settings[f"gpu{self.gpu}"]:
                    self.run_group(stage, group)
        except (Exception, KeyboardInterrupt):
            self.state["status"] = "interrupted"
            self.save()
            raise
        self.state.update(status="complete", active=None)
        self.save()
        self.log("All pretrains, fine-tunes and per-epoch evaluations are complete.")


def main(queue_type=GroupedQueue, version="v28", description=__doc__):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--gpu", type=int, required=True, choices=(0, 1))
    cli.add_argument("--run-dir", required=True, type=Path, help="Shared root for both GPU lanes")
    cli.add_argument("--paths", type=Path, help="Machine-specific path YML")
    cli.add_argument("--config", type=Path, help=f"Override configs/{version}_full.yml in a new study")
    cli.add_argument("--verify-pairs", type=int, help="Use a deterministic subset in a separate study")
    args = cli.parse_args()
    root = args.run_dir.resolve()
    lane = root / f"gpu{args.gpu}"
    lane.mkdir(parents=True, exist_ok=True)
    with run_lock(lane / ".queue.lock"):
        paths = load_paths(args.paths)
        config = args.config
        if config is None and not (root / "protocol.yml").exists():
            config = REPO / f"configs/{version}_full.yml"
        settings, selected = prepare_protocol(root, paths, config, args.verify_pairs)
        key = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        paths = isolated_paths(paths, root, Path(paths["checkpoint_dir"]) / version / key)
        freeze_training_paths(lane / "paths.yml", paths)
        queue = queue_type(lane, args.gpu, paths, settings, [])
        queue.log(f"{selected['selected']} training pairs ({selected['selection_sha256']}), "
                  f"seed {settings['seed']}, stages {settings['full']}, groups {settings[lane.name]}")
        queue.run_stages()


if __name__ == "__main__":
    main()
