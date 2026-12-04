"""Run a serial, resumable teacher comparison on physical GPU 0 (Linux)."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from src.datasets.bit_pairs import enumerate_training_pairs
from tools.epoch_workbook import publish_epoch_workbook
from tools.score_training_epochs import digest
from tools.teacher_sweep_results import metrics_path, report, select


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))


def write_yaml(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")
    os.replace(pending, path)


def build_subset(root, seed):
    """Sample exactly floor(N/3), distributing remainders across scene/modality strata."""
    groups = defaultdict(list)
    for pair in enumerate_training_pairs(root):
        target = Path(pair["image1_path"]).relative_to(root)
        groups[target.parts[:2]].append(target.as_posix())
    count = sum(map(len, groups.values()))
    shares = {group: len(targets) // 3 for group, targets in groups.items()}
    remainder = count // 3 - sum(shares.values())
    for group in sorted(groups, key=lambda g: (-(len(groups[g]) % 3), g))[:remainder]:
        shares[group] += 1
    rng = random.Random(seed)
    targets = sorted(t for g in sorted(groups) for t in rng.sample(sorted(groups[g]), shares[g]))
    if not targets or len(set(targets)) != count // 3:
        raise ValueError("Expected unique training target paths and a non-empty one-third sample")
    return {"seed": seed, "available": count, "selected": len(targets),
            "selection_sha256": hashlib.sha256("\n".join(targets).encode()).hexdigest(),
            "targets": targets}


@contextmanager
def run_lock(path):
    import fcntl

    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def query_gpu(gpu, field):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=" + field, "--format=csv,noheader,nounits"],
        text=True,
    ).strip()


def archives(directory):
    result = {}
    for path in sorted(directory.glob("epoch=*-step=*.ckpt")):
        epoch = int(path.name.split("-")[0].split("=")[1])
        if epoch in result:
            raise ValueError(f"Multiple checkpoints for epoch {epoch} in {directory}")
        result[epoch] = path
    if sorted(result) != list(range(1, len(result) + 1)):
        raise ValueError(f"Missing intermediate epoch archive in {directory}")
    return result


class Sweep:
    def __init__(self, root, settings, paths):
        self.root = root
        self.config = settings
        self.paths = paths
        self.gpu = settings["gpu"]
        self.test_hash = digest(Path(paths["ablation_test_zip"]))
        if self.gpu != 0:
            raise ValueError("This comparison is assigned to physical GPU 0")
        for tier in ("screen", "deep"):
            budget = settings[tier]
            if not (1 <= budget["pretrain"] <= 20 and 1 <= budget["finetune"] <= 10):
                raise ValueError(f"{tier} exceeds the 20+10 epoch budget")
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES=query_gpu(0, "uuid"),
                        CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1",
                        DGIM_PATHS_CONFIG=str(root / "paths.yml"))
        state_file = root / "state.yml"
        self.state = read_yaml(state_file) if state_file.exists() else {
            "started": time.time(), "jobs": {}, "timings": {}, "failures": {}}
        self.deadline = self.state["started"] + settings["hours"] * 3600
        self.draining = False
        self.save()
        publish_epoch_workbook(self.root)

    def save(self):
        write_yaml(self.root / "state.yml", self.state)

    def log(self, message):
        line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
        print(line, flush=True)
        with (self.root / "queue.txt").open("a", encoding="utf-8") as stream:
            print(line, file=stream)

    def remaining(self):
        return self.deadline - time.time()

    def execute(self, argv, log, reserve_seconds=0):
        # Training owns the card exclusively. Do not start it beside an unrelated CUDA job.
        waiting = False
        if argv[0] == "train.py":
            while True:
                remaining = self.remaining() - reserve_seconds
                if remaining <= 0:
                    raise TimeoutError("Retaining time for outstanding full-test evaluations")
                apps = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=process_name",
                                                "--format=csv,noheader,nounits"], text=True).splitlines()
                occupied = any(name.strip() not in ("", "/opt/todesk/bin/ToDesk_Session") for name in apps)
                if not occupied and int(query_gpu(0, "memory.used")) < 2048:
                    break
                if not waiting:
                    self.log("GPU 0 is occupied; waiting before starting the next training process")
                    waiting = True
                time.sleep(min(30, remaining))
        start = time.monotonic()
        with log.open("ab") as stream:
            cmd = [sys.executable, "-u", *map(str, argv)]
            timeout = None if self.draining else self.remaining() - reserve_seconds
            if timeout is not None and timeout <= 0:
                raise TimeoutError("Sweep wall-clock budget reached")
            proc = subprocess.Popen(cmd, cwd=REPO, env=self.env, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Sweep wall-clock budget reached") from exc
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            if code:
                raise subprocess.CalledProcessError(code, cmd)
        return time.monotonic() - start

    def record_time(self, name, seconds, epochs):
        record = self.state["timings"].setdefault(name, {"seconds": 0, "epochs": 0})
        record["seconds"] += seconds
        record["epochs"] += epochs
        self.save()

    def cost(self, pre, fine):
        """Wall seconds for training *and* full-test scoring, from completed work."""
        times = self.state["timings"]
        if not all(k in times for k in ("pretrain", "finetune", "score")):
            return float("inf")
        seconds = {k: row["seconds"] / row["epochs"] for k, row in times.items()}
        return 1.15 * (pre * seconds["pretrain"] + fine * seconds["finetune"]
                       + (pre + fine) * seconds["score"])

    def score(self, arm, stage, checkpoint, epoch):
        output = arm / "metrics" / f"{stage}-e{epoch:03d}.json"
        output.parent.mkdir(exist_ok=True)
        stat = checkpoint.stat()
        if output.exists():
            result = json.loads(output.read_text(encoding="utf-8"))
            if (result["epoch"] == epoch and result["stage"] == stage
                    and Path(result["checkpoint"]).resolve() == checkpoint.resolve()
                    and result["metrics"]["pairs"] == 890 and result["zip_sha256"] == self.test_hash
                    and result["checkpoint_size"] == stat.st_size and result["checkpoint_mtime_ns"] == stat.st_mtime_ns):
                return result["metrics"]
        seconds = self.execute(
            ["tools/score_training_epochs.py", "--checkpoint", checkpoint,
             "--test-zip", self.paths["ablation_test_zip"], "--output", output],
            arm / "eval.txt",
        )
        result = json.loads(output.read_text(encoding="utf-8"))
        metrics = result["metrics"]
        if metrics["pairs"] != 890 or result["epoch"] != epoch or result["stage"] != stage:
            raise ValueError(f"Incomplete or mismatched metrics in {output}")
        self.record_time("score", seconds, 1)
        self.log(f"{arm.name} {stage} e{epoch}: Pre {metrics['pre']:.3%}, NCM {metrics['ncm']:.1f}")
        return metrics

    def attempt_score(self, arm, stage, checkpoint, epoch, *, publish=True):
        pending = self.state.setdefault("unscored", {})
        try:
            metrics = self.score(arm, stage, checkpoint, epoch)
            if publish:
                publish_epoch_workbook(self.root, required=arm / "metrics" / f"{stage}-e{epoch:03d}.json")
        except TimeoutError:
            raise
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
            pending[str(checkpoint)] = str(exc)
            self.log(f"Could not score {checkpoint.name} ({arm.name}/{stage}): {exc}")
            self.save()
            return None
        if pending.pop(str(checkpoint), None) is not None:
            self.save()
        return metrics

    def finish_scores(self):
        """Drain already-written archives even when a stage failed or the training deadline passed."""
        self.draining = True
        for arm in sorted(self.root.iterdir()):
            if not arm.is_dir() or not any(arm.glob("*_pretrain.yml")) and not any(arm.glob("*_finetune.yml")):
                continue
            for stage in ("pretrain", "finetune"):
                ckpts = Path(self.paths["checkpoint_dir"]) / arm.name / stage / self.root.name
                for ckpt in sorted(ckpts.glob("epoch=*-step=*.ckpt")):
                    epoch = int(ckpt.name.split("-")[0].split("=")[1])
                    self.attempt_score(arm, stage, ckpt, epoch, publish=False)
        publish_epoch_workbook(self.root)
        report(self.root, self.config)
        if self.state.get("unscored"):
            raise RuntimeError("Some checkpoints could not be scored; see state.yml and the corresponding eval.txt")

    def stage(self, name, seed, tier, stage, teacher, init=None):
        # Deep pretraining continues exactly the screening trajectory. Its
        # finetune starts a fresh optimizer from the extended final checkpoint.
        pre_arm = f"{name}_s{seed}"
        arm_name = pre_arm if tier == "screen" or stage == "pretrain" else f"{pre_arm}_deep"
        arm = self.root / arm_name
        arm.mkdir(exist_ok=True)
        end = self.config[tier][stage]
        trainer = {**self.config["base_trainer"], **self.config["trainer"], **self.config[stage],
                   "STAGE": stage, "EXP_NAME": arm_name, "RUN_NAME": self.root.name,
                   "MAX_EPOCHS": end, "SEED": seed, "DEVICES": 1, "NUM_NODES": 1,
                   "NUM_WORKERS": 0, "EARLY_STOP_ENABLED": False,
                   "SAVE_EVERY_N_EPOCHS": 1, "SAVE_LAST": False}
        teacher = {**teacher, "ENABLED": stage == "pretrain" and teacher["ENABLED"]}
        config = {"DGIM": {"BACKBONE_TYPE": "RepVGG"}, "DATASET": {"MGDPT_IMG_RESIZE": 512},
                  "TRAINER": trainer, "TEACHER": teacher}
        cfg = arm / f"{tier}_{stage}.yml"
        write_yaml(cfg, config)
        ckpts = Path(self.paths["checkpoint_dir"]) / arm_name / stage / self.root.name
        available = archives(ckpts)
        for epoch in range(1, end + 1):
            if epoch not in available:
                cmd = ["train.py", "--config", cfg, "--stage", stage, "--paths", self.root / "paths.yml",
                       "--gpu-headroom-gb", str(self.config["gpu_headroom_gb"]),
                       "--stop-after-epoch", str(epoch)]
                if epoch > 1:
                    cmd += ["--resume", available[epoch - 1]]
                else:
                    cmd += ["--fresh"]
                    if init is not None:
                        cmd += ["--pretrained", init]
                self.log(f"{arm_name}: {stage} epoch {epoch}/{end}")
                score_time = self.state["timings"].get("score")
                reserve = (score_time["seconds"] / score_time["epochs"] * 1.15 if score_time else 0)
                seconds = self.execute(cmd, arm / f"{stage}.txt", reserve)
                available = archives(ckpts)
                if max(available, default=0) != epoch:
                    raise ValueError(f"{arm_name}/{stage} did not stop at requested archive {epoch}")
                self.record_time(stage, seconds, 1)
            metrics = self.attempt_score(arm, stage, available[epoch], epoch)
            if metrics is None:
                # A checkpoint can survive a transient scorer or workbook write failure.
                metrics = self.attempt_score(arm, stage, available[epoch], epoch)
            if metrics is None:
                raise ValueError(f"Missing published {arm_name}/{stage} result for epoch {epoch}")
        report(self.root, self.config)
        return available[end], metrics

    def experiment(self, name, seed, tier):
        key = f"{name}/seed{seed}/{tier}"
        if key in self.state["jobs"]:
            return self.state["jobs"][key]
        options = {**self.config["primary"], **self.config["variants"]}
        teacher = {"ENABLED": True, **self.config["teacher"], **options[name]}
        self.log(f"Starting {key}")
        try:
            checkpoint, _ = self.stage(name, seed, tier, "pretrain", teacher)
            _, metrics = self.stage(name, seed, tier, "finetune", teacher, checkpoint)
            if metrics is None:
                raise ValueError("The final finetune evaluation is outstanding")
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
            if isinstance(exc, TimeoutError):
                raise
            self.state["failures"][key] = str(exc)
            self.log(f"Failed {key}: {exc}. Continuing independent experiments.")
            self.save()
            return None
        self.state["jobs"][key] = metrics
        self.state["failures"].pop(key, None)
        self.save()
        return metrics

    def run(self):
        cfg = self.config
        seed, *repeats = cfg["seeds"]
        primary, variants = list(cfg["primary"]), list(cfg["variants"])
        if not primary or primary[0] != "control" or cfg["primary"]["control"]["ENABLED"]:
            raise ValueError("The first primary arm must be the teacher-disabled control")
        for name in primary:
            self.experiment(name, seed, "screen")
        screen, deep = cfg["screen"], cfg["deep"]
        cost = self.cost(screen["pretrain"], screen["finetune"])
        extension = self.cost(deep["pretrain"] - screen["pretrain"], deep["finetune"])
        self.log(f"Measured projection with 15% allowance: {cost/3600:.2f} h per screening arm, "
                 f"{extension/3600:.2f} h per extension. Remaining {self.remaining()/3600:.2f} h.")
        # Protect a long matched control/finalist comparison and a paired
        # independent seed before spending spare time on schedule/weight variants.
        reserve = (cfg["finalists"] + 1) * extension + (2 * cost if repeats else 0)
        if "finalists" not in self.state:
            for name in variants:
                if self.remaining() < cost + reserve:
                    break
                self.experiment(name, seed, "screen")
                cost = self.cost(screen["pretrain"], screen["finetune"])
            if not metrics_path(self.root, "control", seed, "screen", "pretrain", screen["pretrain"]).exists():
                self.log("The screening control has no complete pretraining endpoint. Deferring selection.")
                return
            candidates = select(self.root, [*primary[1:], *variants], seed, screen["pretrain"])
            if not candidates:
                self.log("No guided pretraining endpoint is available for paired selection.")
                return
            self.state["finalists"] = candidates[:cfg["finalists"]]
            self.save()
        finalists = self.state["finalists"]
        if not finalists or f"control/seed{seed}/screen" not in self.state["jobs"]:
            self.log("Insufficient completed controls/candidates for a matched follow-up")
            return
        def matched(seed_number, tier, unit_cost):
            pair = ["control", finalists[0]]
            missing = sum(f"{name}/seed{seed_number}/{tier}" not in self.state["jobs"] for name in pair)
            if missing and self.remaining() < unit_cost * missing:
                return False
            for name in [*pair, *finalists[1:]]:
                if name in pair or self.remaining() >= unit_cost:
                    self.experiment(name, seed_number, tier)
            return True

        matched(seed, "deep", extension)
        for replicate in [*repeats, *cfg.get("reserve_seeds", [])]:
            # Reserve seeds test repeatability of the same prespecified finalists.
            # Once the lower target is met, do not start another optional pair.
            elapsed_hours = (time.time() - self.state["started"]) / 3600
            if replicate not in repeats and elapsed_hours >= cfg.get("target_min_hours", 48):
                break
            if not matched(replicate, "screen", cost):
                break
            matched(replicate, "deep", extension)
        self.log(f"Finished {len(self.state['jobs'])} two-stage comparisons. Recorded failures: "
                 f"{list(self.state['failures'])}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, help="unique sweep directory; reuse to resume")
    cli.add_argument("--plan-only", action="store_true", help="inspect the fixed sample and schedule on CPU")
    cli.add_argument("--config", type=Path, help="sweep YAML (default: paths.teacher_sweep_config)")
    cli.add_argument("--paths", type=Path, help="machine-specific resource paths")
    args = cli.parse_args()
    if args.plan_only:
        paths = load_paths(args.paths)
        config = read_yaml(args.config or paths["teacher_sweep_config"])
        subset = build_subset(paths["train_data_root"], config["subset_seed"])
        print(yaml.safe_dump({"available": subset["available"], "selected": subset["selected"],
                              "selection_sha256": subset["selection_sha256"], "gpu": config["gpu"],
                              "epochs": {k: config[k] for k in ("screen", "deep")},
                              "primary": list(config["primary"]), "variants": list(config["variants"]),
                              "seeds": config["seeds"], "budget_hours": config["hours"]}, sort_keys=False))
        return
    if args.run_dir is None:
        cli.error("--run-dir is required for training")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root / ".queue.lock"):
        cfg_file, paths_file = root / "sweep.yml", root / "paths.yml"
        if paths_file.exists():
            paths = load_paths(paths_file)
        else:
            paths = load_paths(args.paths)
            # Two different sweep directories can share a basename. Keep their
            # automatically resumed checkpoints isolated in the configured store.
            location = hashlib.sha256(str(root).encode()).hexdigest()[:12]
            paths.update(train_pairs_manifest=str(root / "subset.yml"),
                         checkpoint_dir=str(Path(paths["checkpoint_dir"]) / "teacher_sweeps" / location),
                         pretrain_init_checkpoint=None, finetune_init_checkpoint=None,
                         pretrain_resume_checkpoint=None, finetune_resume_checkpoint=None)
            write_yaml(paths_file, {"paths": paths})
        if cfg_file.exists():
            config = read_yaml(cfg_file)
        else:
            config = read_yaml(args.config or paths["teacher_sweep_config"])
            config["base_trainer"] = read_yaml(paths["repvgg_ablation_config"])["TRAINER"]
            write_yaml(cfg_file, config)
        subset_file = Path(paths["train_pairs_manifest"])
        subset = build_subset(paths["train_data_root"], config["subset_seed"])
        if subset_file.exists():
            if read_yaml(subset_file) != subset:
                raise ValueError(f"The training pairs no longer match {subset_file}")
        else:
            write_yaml(subset_file, subset)
        sweep = Sweep(root, config, paths)
        sweep.log(f"Fixed {subset['selected']}/{subset['available']} training pairs, "
                  f"SHA256 {subset['selection_sha256']}. GPU 0, {config['hours']} h budget.")
        try:
            sweep.run()
        except TimeoutError:
            sweep.log("Stopping new training at the budget cutoff; scoring the remaining saved epochs.")
        finally:
            sweep.finish_scores()


if __name__ == "__main__":
    main()
