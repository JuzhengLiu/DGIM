"""Paired, seed-66 DGIM comparisons on one physical GPU per queue."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from tools.epoch_workbook import publish_epoch_workbook
from tools.score_training_epochs import archive_digest, atomic_json, query_card, score_one
from tools.teacher_sweep import archives, build_subset, read_yaml, run_lock, write_yaml
from tools.teacher_sweep_results import METRICS, SIGNS, SUBSETS, read_group


def load_experiment_settings(config_file):
    config_file = Path(config_file)
    settings = read_yaml(config_file)
    base_file = settings.pop("base_config", None)
    if base_file is None:
        return settings
    base = read_yaml(config_file.parent / base_file)
    for key, value in settings.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return base


def make_arm_spec(settings, gpu, name, batch, teacher_overrides=None):
    teacher = {"ENABLED": False, "WEIGHT": 0.0}
    backbone = "RepVGG"
    if not name.startswith("control_b"):
        if gpu == 0:
            backbone = settings["backbones"][name]
        else:
            teacher = {"ENABLED": True, **settings["teacher"], **settings["guidance"][name],
                       **(teacher_overrides or {})}
    return {"name": name, "batch": batch, "backbone": backbone, "teacher": teacher}


def make_arm_config(settings, arm, run_name, stage, epochs):
    trainer = {**settings["trainer"], **settings[stage]}
    profile = settings.get("batch_profile")
    if profile and arm["batch"] >= profile["checkpoint_from_batch"]:
        trainer["CHECKPOINT_COARSE"] = True
    return {
        "DGIM": {"BACKBONE_TYPE": arm["backbone"], "SHARED_HEAD_SEED": settings["seed"]},
        "DATASET": {"MGDPT_IMG_RESIZE": 512},
        "TRAINER": {**trainer, "STAGE": stage,
                    "EXP_NAME": arm["name"], "RUN_NAME": run_name, "MAX_EPOCHS": epochs,
                    "SEED": settings["seed"], "BATCH_SIZE": arm["batch"]},
        "TEACHER": {**arm["teacher"], "ENABLED": stage == "pretrain" and arm["teacher"]["ENABLED"]},
    }


def make_plan(settings, gpu, calibration):
    names = settings["backbones"] if gpu == 0 else settings["guidance"]
    if calibration["gpu"] != gpu or set(names) != set(calibration["batches"]):
        raise ValueError("Calibration must specify this GPU and a physical batch for each candidate")
    profile = settings.get("batch_profile")
    batches = profile["batches"] if profile else calibration["batches"]
    if set(batches) != set(names):
        raise ValueError("Batch profile must specify all candidates on this GPU")
    if not all(type(b) is int and b > 0 for b in batches.values()):
        raise ValueError("Batch sizes must be positive integers")
    fixed = settings.get("fixed_physical_batch")
    if fixed is not None and (type(fixed) is not int or set(batches.values()) != {fixed}):
        raise ValueError(f"All calibrated physical batches must equal fixed_physical_batch={fixed}")
    a, b = ("repvit30", "repvit14") if gpu == 0 else ("hard_negative", "student_only")
    if batches[a] != batches[b]:
        raise ValueError(f"{a} and {b} require the same measured physical batch size")
    overrides = calibration.get("teacher_overrides", {})
    control_batches = list(dict.fromkeys(batches[name] for name in names))
    plan = [make_arm_spec(settings, gpu, f"control_b{batch}", batch) for batch in control_batches]
    for name in names:
        # Student-only ranking uses the same coefficient and schedule as its DINO counterpart.
        selected = overrides.get("hard_negative" if name == "student_only" else name)
        arm = make_arm_spec(settings, gpu, name, batches[name], selected)
        if name == "student_only":
            arm["teacher"]["MODE"] = "decision_rank_student"
        plan.append(arm)
    return plan


def experiment_name(name, tier, stage):
    return name + "_deep" if tier == "deep" and stage == "finetune" else name


def result_name(arm):
    return arm.get("result_name", arm["name"])


class TrainingMemoryLimit(RuntimeError):
    pass


class QueueReplanned(Exception):
    pass


def training_memory_error(exc, log, start_offset):
    if isinstance(exc, RuntimeError) and " board budget: sampled " in str(exc):
        return str(exc)
    if not isinstance(exc, subprocess.CalledProcessError):
        return None
    with log.open("rb") as reader:
        reader.seek(max(start_offset, log.stat().st_size - 131072))
        lines = reader.read().decode("utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if any(token in line.lower() for token in (
                "cuda out of memory", "cuda error: out of memory", "torch.outofmemoryerror",
                "torch.cuda.outofmemoryerror", "cudnn_status_alloc_failed")):
            return line.strip()[:1000]
    return None


def score_path(root, name, tier, stage, epoch):
    return root / experiment_name(name, tier, stage) / "metrics" / f"{stage}-e{epoch:03d}.json"


def select_winner(root, settings, arms):
    """Rank matched 600-pair differences, using both fixed stage ends and no held-out data."""
    deltas = {}
    for arm in arms:
        control = f"control_b{arm['batch']}"
        stages = {}
        for stage, epoch in settings["screen"].items():
            p = score_path(root, result_name(arm), "screen", stage, epoch)
            ref = score_path(root, control, "screen", stage, epoch)
            if not p.exists() or not ref.exists():
                break
            own, base = read_group(p, "expanded600"), read_group(ref, "expanded600")
            stages[stage] = [sign * (v - b) for sign, v, b in zip(SIGNS, own, base)]
        if len(stages) == 2:
            deltas[arm["name"]] = stages
    def key(name):
        stages = deltas[name]
        wins = {stage: sum(x > 0 for x in row) for stage, row in stages.items()}
        ranks = [1 + sum(other[stage][i] > stages[stage][i] for other in deltas.values())
                 for stage in ("finetune", "pretrain") for i in range(len(METRICS))]
        return (-int(wins["finetune"] == 4), -min(wins.values()), -sum(wins.values()),
                -wins["finetune"], max(ranks), sum(ranks), -stages["finetune"][0], name)
    return min(deltas, key=key) if deltas else None


def epoch_losses(result):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(result["training_log_dir"], size_guidance={"scalars": 0}).Reload()
    values = {tag[len("train/epoch_"):]: item.value for tag in events.Tags()["scalars"]
              if tag.startswith("train/epoch_") for item in events.Scalars(tag)
              if item.step == result["step"] - 1}
    values.update({tag: item.value for tag in events.Tags()["scalars"] if tag.startswith("guide/")
                   for item in events.Scalars(tag) if item.step == result["step"] - 1})
    if "loss_match" not in values:
        raise ValueError(f"Epoch loss at step {result['step'] - 1} missing from {result['training_log_dir']}")
    return values


def read_batch_profile(path, gpu):
    profile = read_yaml(path)
    return {"batches": profile[f"gpu{gpu}"], "checkpoint_from_batch": profile["checkpoint_from_batch"]}


def prepare(root, gpu, path_config, config_file, calibration_file, profile_file=None):
    path_snapshot = root / "paths.yml"
    first = not path_snapshot.exists()
    paths = load_paths(path_config if first else path_snapshot)
    if first:
        run_key = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        paths.update(train_pairs_manifest=str(root / "subset.yml"),
                     checkpoint_dir=str(Path(paths["checkpoint_dir"]) / "paired_experiments" / run_key),
                     pretrain_resume_checkpoint=None, finetune_resume_checkpoint=None,
                     pretrain_init_checkpoint=None, finetune_init_checkpoint=None)
        write_yaml(path_snapshot, {"paths": paths})
    settings_file = root / "experiments.yml"
    profile = read_batch_profile(profile_file, gpu) if profile_file else None
    if not settings_file.exists():
        settings = load_experiment_settings(config_file or paths["paired_experiments_config"])
        if profile:
            settings["batch_profile"] = profile
        write_yaml(settings_file, settings)
    else:
        settings = read_yaml(settings_file)
        if profile and settings.get("batch_profile") != profile:
            raise ValueError("Different batch profile in this run directory; use a new --run-dir")
    calibration_copy = root / "calibration.yml"
    if not calibration_copy.exists():
        if not calibration_file:
            raise ValueError("--calibration is required for a new run")
        selected = read_yaml(calibration_file)
        make_plan(settings, gpu, selected)
        write_yaml(calibration_copy, selected)
    arms = make_plan(settings, gpu, read_yaml(calibration_copy))
    subset = build_subset(paths["train_data_root"], settings["subset_seed"])
    if subset["selection_sha256"] != settings["subset_sha256"]:
        raise ValueError("Training manifest does not match the fixed 1/3 BIT reference")
    manifest = Path(paths["train_pairs_manifest"])
    if manifest.exists() and read_yaml(manifest) != subset:
        raise ValueError("Saved training manifest differs from configured dataset")
    write_yaml(manifest, subset)
    return Queue(root, gpu, paths, settings, arms)


class Queue:
    enforce_board_limit = True

    def __init__(self, root, gpu, paths, settings, arms):
        self.root, self.gpu, self.paths, self.settings = root, gpu, paths, settings
        self.candidates = {a["name"]: a for a in arms if not a["name"].startswith("control_b")}
        self.test_hash = archive_digest(Path(paths["ablation_test_zip"]))
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES=query_card("--query-gpu=uuid", gpu),
                        CUDA_DEVICE_ORDER="PCI_BUS_ID", DGIM_PATHS_CONFIG=str(root / "paths.yml"))
        state_file = root / "state.yml"
        self.state = read_yaml(state_file) if state_file.exists() else {
            "started": time.time(), "completed": {}, "failures": {}, "status": "running"}
        self.refresh_plan()

    def refresh_plan(self):
        replacements = self.state.get("batch_overrides", {})
        if self.settings.get("batch_profile") and replacements:
            raise ValueError("Fixed batch profiles require a run directory without batch overrides")
        fixed = self.settings.get("fixed_physical_batch")
        if fixed is not None and any(batch != fixed for batch in replacements.values()):
            raise ValueError("Saved batch overrides conflict with fixed_physical_batch; use a new run directory")
        candidates = {}
        for name, original in self.candidates.items():
            if name in replacements:
                batch = replacements[name]
                candidates[name] = {**original, "batch": batch, "result_name": f"{name}__b{batch}"}
            else:
                candidates[name] = original
        batches = dict.fromkeys(a["batch"] for a in candidates.values())
        self.arms = {f"control_b{b}": make_arm_spec(self.settings, self.gpu, f"control_b{b}", b)
                     for b in batches}
        self.arms.update(candidates)

    def lower_batch(self, name, tier, reason):
        batch = self.arms[name]["batch"]
        key = f"{name}/{tier}"
        if name.startswith("control_b"):
            unusable = self.state.setdefault("unusable_controls", {})
            unusable[key] = reason
            impacted = [n for n in self.candidates if self.arms[n]["batch"] == batch]
            if tier == "deep":
                impacted = [self.state["winner"]]
        else:
            impacted = [name[:-len("_shuffled")] if name.endswith("_shuffled") else name]
        family = ("repvit30", "repvit14") if self.gpu == 0 else ("hard_negative", "student_only")
        if any(n in impacted for n in family):
            impacted = list(dict.fromkeys([*impacted, *family]))
        new = batch - 1
        bad = self.state.get("unusable_controls", {})
        while new > 0 and f"control_b{new}/screen" in bad:
            new -= 1
        floor = batch if self.settings.get("batch_profile") else self.settings.get("fixed_physical_batch", 1)
        if new < floor:
            self.state["failures"][key] = f"TrainingMemoryLimit at minimum batch {batch}: {reason}"
            self.log(f"{key} has no lower eligible physical batch after failure at batch {batch}: {reason}")
            self.save()
            return
        previous = {n: result_name(self.arms[n]) for n in impacted}
        self.state.setdefault("batch_overrides", {}).update(dict.fromkeys(impacted, new))
        retired = {key} if name.startswith("control_b") else set()
        for n in impacted:
            retired.update(f"{job}/{phase}" for job in (n, n + "_shuffled") for phase in ("screen", "deep"))
        archive = {}
        for ledger in ("completed", "failures"):
            archive[ledger] = {k: self.state[ledger].pop(k) for k in sorted(retired) if k in self.state[ledger]}
        event = {"time": time.time(), "trigger": key, "reason": reason, "old_batch": batch, "new_batch": new,
                 "retired_result_dirs": previous, "replacement_result_dirs": {n: f"{n}__b{new}" for n in impacted},
                 "retired_jobs": archive}
        self.state.setdefault("memory_replans", []).append(event)
        self.state["winner"] = self.state["active"] = None
        self.save()
        self.refresh_plan()
        self.report()
        self.log(f"Memory limit in {key}: {reason}. Restarting {', '.join(impacted)} at paired batch {new}; "
                 f"previous checkpoints and measurements remain archived.")
        raise QueueReplanned()

    def log(self, message):
        line = f"{datetime.now().isoformat(timespec='seconds')} GPU {self.gpu} {message}"
        print(line, flush=True)
        with (self.root / "queue.txt").open("a", encoding="utf-8") as f:
            print(line, file=f)

    def save(self):
        write_yaml(self.root / "state.yml", self.state)

    def stage_config(self, arm, stage, end):
        return make_arm_config(self.settings, arm, self.root.name, stage, end)

    def after_epoch(self, arm, tier, stage, epoch, checkpoint):
        """Additional measurements registered by a study at selected epochs."""

    def stage(self, arm, tier, stage, parent=None):
        name = experiment_name(result_name(arm), tier, stage)
        work = self.root / name
        work.mkdir(exist_ok=True)
        end = self.settings[tier][stage]
        cfg = work / f"{tier}_{stage}.yml"
        write_yaml(cfg, self.stage_config({**arm, "name": name}, stage, end))
        ckpts = Path(self.paths["checkpoint_dir"]) / name / stage / self.root.name
        available = archives(ckpts)
        board_target = self.settings["board_limit_gb"]
        board_limit = board_target if self.enforce_board_limit else None
        for epoch in range(1, end + 1):
            metrics_path = score_path(self.root, result_name(arm), tier, stage, epoch)
            receipt = work / "runtime" / f"{stage}-e{epoch:03d}.json"
            if epoch not in available:
                from tools.board_budget import run_limited
                args = [sys.executable, "-u", "train.py", "--config", str(cfg), "--stage", stage,
                        "--paths", str(self.root / "paths.yml"), "--stop-after-epoch", str(epoch)]
                if self.enforce_board_limit:
                    args += ["--board-limit-gb", str(board_limit)]
                    headroom = self.settings.get("gpu_headroom_gb", 3)
                    if headroom is not None:
                        args += ["--gpu-headroom-gb", str(headroom)]
                if epoch > 1:
                    args += ["--resume", str(available[epoch - 1])]
                else:
                    args += ["--fresh"]
                    if parent is not None:
                        args += ["--pretrained", str(parent)]
                self.log(f"{name} {stage} {epoch}/{end}, batch {arm['batch']}")
                start = time.monotonic()
                train_log = work / f"{stage}.txt"
                with train_log.open("ab") as f:
                    offset = f.tell()
                    try:
                        peak = run_limited(args, REPO, self.env, f, self.gpu, board_limit)
                    except (subprocess.CalledProcessError, RuntimeError) as exc:
                        f.flush()
                        reason = training_memory_error(exc, train_log, offset)
                        if reason:
                            raise TrainingMemoryLimit(reason) from exc
                        raise
                atomic_json(receipt, {"training_seconds": time.monotonic() - start, "training_peak_GB": peak})
                if not self.enforce_board_limit and peak > board_target:
                    self.log(f"{name} {stage} e{epoch} finished with board peak {peak:.3f} GB "
                             f"(target {board_target:.3f} GB)")
                available = archives(ckpts)
                if epoch not in available:
                    raise ValueError(f"Missing completed checkpoint for {name} {stage} {epoch}")
            checkpoint = available[epoch]
            previous = None
            if metrics_path.exists():
                try:
                    previous = json.loads(metrics_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass
            if (previous and "epoch_losses" in previous and previous["physical_gpu"] == self.gpu
                    and previous["checkpoint"] == str(checkpoint) and previous["zip_sha256"] == self.test_hash
                    and previous["checkpoint_mtime_ns"] == checkpoint.stat().st_mtime_ns):
                publish_epoch_workbook(self.root, required=metrics_path)
                self.after_epoch(arm, tier, stage, epoch, checkpoint)
                continue
            start = time.monotonic()
            rec = score_one(checkpoint, self.paths["ablation_test_zip"], metrics_path, self.test_hash,
                            gpu=self.gpu, diagnostics=True, board_limit_gb=board_limit)
            rec["evaluation_seconds"] = time.monotonic() - start
            rec["epoch_losses"] = epoch_losses(rec)
            if receipt.exists():
                rec.update(json.loads(receipt.read_text(encoding="utf-8")))
            atomic_json(metrics_path, rec)
            publish_epoch_workbook(self.root, required=metrics_path)
            self.after_epoch(arm, tier, stage, epoch, checkpoint)
            self.log(f"{name} {stage} e{epoch}: 890 pairs, Pre {rec['metrics']['pre']:.2%}, "
                     f"NCM {rec['metrics']['ncm']:.2f}")
        return available[end]

    def experiment(self, name, tier):
        key = f"{name}/{tier}"
        if key in self.state["completed"]:
            return
        self.state["active"] = key
        self.save()
        start = time.monotonic()
        try:
            parent = self.stage(self.arms[name], tier, "pretrain")
            self.stage(self.arms[name], tier, "finetune", parent)
        except TrainingMemoryLimit as exc:
            self.lower_batch(name, tier, str(exc))
        except (OSError, RuntimeError, MemoryError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            self.state["failures"][key] = f"{type(exc).__name__}: {exc}"
            self.log(f"Failed {key}: {exc}. Proceeding to the next comparison.")
        else:
            self.state["completed"][key] = {"completed": time.time(), "session_seconds": time.monotonic() - start}
            self.state["failures"].pop(key, None)
            self.report()
            self.update_projection()
        self.save()

    def update_projection(self):
        timings = {"pretrain": [], "finetune": []}
        active = {folder for arm in self.arms.values()
                  for folder in (result_name(arm), experiment_name(result_name(arm), "deep", "finetune"))}
        for p in self.root.glob("*/runtime/*.json"):
            if p.parent.parent.name not in active:
                continue
            stage = p.name.split("-e")[0]
            score = p.parent.parent / "metrics" / p.name
            if score.exists():
                record = json.loads(score.read_text(encoding="utf-8"))
                if record.get("evaluation_seconds") is not None:
                    timings[stage].append(record["training_seconds"] + record["evaluation_seconds"])
        if not all(timings.values()):
            return
        # One shuffled screen for GPU 1 and two 18+8 extensions for each queue.
        n_screen = sum(not n.endswith("_shuffled") for n in self.arms) + int(self.gpu == 1)
        short, long = self.settings["screen"], self.settings["deep"]
        total = {"pretrain": n_screen*short["pretrain"] + 2*(long["pretrain"]-short["pretrain"]),
                 "finetune": n_screen*short["finetune"] + 2*long["finetune"]}
        hours = sum(max(0, total[k] - len(v)) * sum(v)/len(v) for k,v in timings.items()) / 3600
        self.state["estimated_hours_remaining"] = round(hours, 2)
        self.log(f"Estimated {hours:.1f} h remaining at the measured train + full-test rate")

    def run_jobs(self, jobs):
        for name, tier in jobs:
            old_control_error = self.state.get("unusable_controls", {}).get(f"{name}/{tier}")
            if old_control_error:
                self.lower_batch(name, tier, old_control_error)
                continue
            self.experiment(name, tier)
        # A failed scoring/publication may only need its saved checkpoint; retry once before selection.
        for name, tier in jobs:
            error = self.state["failures"].get(f"{name}/{tier}", "")
            if error and not error.startswith("TrainingMemoryLimit at minimum batch"):
                self.experiment(name, tier)

    def report(self):
        fields = ["candidate", "result_dir", "control", "batch", "schedule", "stage", "epoch", "subset", "pairs",
                  *METRICS, "delta_pre_pp", "delta_ncm", "delta_sr_pp", "delta_rmse_px", "all_four_better"]
        tmp = self.root / "comparison.csv.tmp"
        with tmp.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for name, arm in self.arms.items():
                control = f"control_b{arm['batch']}"
                for tier in ("screen", "deep"):
                    for stage, epoch in self.settings[tier].items():
                        p = score_path(self.root, result_name(arm), tier, stage, epoch)
                        if not p.exists():
                            continue
                        ref = score_path(self.root, control, tier, stage, epoch)
                        for subset, (_, pairs) in SUBSETS.items():
                            values = read_group(p, subset)
                            row = dict(candidate=name, result_dir=result_name(arm), control=control, batch=arm["batch"], schedule=tier,
                                       stage=stage, epoch=epoch, subset=subset, pairs=pairs, **dict(zip(METRICS, values)))
                            if ref.exists() and name != control:
                                base = read_group(ref, subset)
                                deltas = [x-y for x,y in zip(values, base)]
                                row.update(delta_pre_pp=100*deltas[0], delta_ncm=deltas[1],
                                           delta_sr_pp=100*deltas[2], delta_rmse_px=deltas[3],
                                           all_four_better=all(x*y > 0 for x,y in zip(deltas, SIGNS)))
                            writer.writerow(row)
        os.replace(tmp, self.root/"comparison.csv")

    def run(self):
        self.state["status"] = "running"
        self.save()
        self.log(f"Seed {self.settings['seed']}; fixed 1/3 BIT. Screening: {', '.join(self.arms)}. "
                 f"Wall-time target {self.settings['target_hours']} h; all mandatory arms are scheduled.")
        publish_epoch_workbook(self.root)
        while True:
            try:
                winner = self.run_plan()
                break
            except QueueReplanned:
                continue
        self.report()
        self.state["active"] = None
        self.state["status"] = "incomplete" if self.state["failures"] or not winner else "complete"
        self.save()
        self.log(f"{self.state['status']}: {len(self.state['completed'])} completed comparisons; "
                 f"failures {list(self.state['failures'])}.")
        if self.state["status"] == "incomplete":
            raise SystemExit(1)

    def run_plan(self):
        self.run_jobs([(name, "screen") for name in self.arms if not name.endswith("_shuffled")])
        names = self.settings["backbone_finalists" if self.gpu == 0 else "guidance_finalists"]
        complete = [self.arms[n] for n in names if f"{n}/screen" in self.state["completed"]
                    and f"control_b{self.arms[n]['batch']}/screen" in self.state["completed"]]
        winner = select_winner(self.root, self.settings, complete)
        self.state["winner"] = winner
        self.save()
        if winner:
            arm = self.arms[winner]
            self.log(f"Selected {winner} using fixed pretrain/finetune endpoints on Expanded MRSI 600")
            if self.gpu == 1:
                shuffled = {**arm, "name": winner+"_shuffled", "result_name": result_name(arm)+"_shuffled",
                            "teacher": {**arm["teacher"], "SHUFFLE": True}}
                self.arms[shuffled["name"]] = shuffled
                self.run_jobs([(shuffled["name"], "screen")])
            self.run_jobs([(f"control_b{arm['batch']}", "deep"), (winner, "deep")])
        return winner


def main(gpu):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--paths", type=Path)
    cli.add_argument("--config", type=Path, help="experiment settings on first launch")
    cli.add_argument("--batch-profile", type=Path, help="fixed physical batch sizes per candidate; retains calibrated teacher strengths")
    cli.add_argument("--calibration", type=Path, help="measured batch sizes and teacher settings on first launch")
    args = cli.parse_args()
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root / ".queue.lock"):
        queue = prepare(root, gpu, args.paths, args.config, args.calibration, args.batch_profile)
        queue.run()
