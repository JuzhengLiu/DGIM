"""Compare numeric training states for P1, P2 and F1 on fixed BIT pairs."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from tools.board_budget import run_limited
from tools.paired_experiments import epoch_losses
from tools.run_v21 import first_batch_signature
from tools.run_v22 import isolated_paths, load_settings, manifest, spec, stage_config, training_targets
from tools.score_training_epochs import atomic_json, metadata, query_card
from tools.teacher_sweep import archives, write_yaml


def digest_state(value):
    """Bind names, shapes, dtypes and numerical bytes, ignoring serialization storage IDs."""
    import torch
    h = hashlib.sha256()

    def emit(data):
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    def visit(obj):
        emit(type(obj).__name__.encode())
        if isinstance(obj, torch.Tensor):
            t = obj.detach().cpu().contiguous()
            emit(str(t.dtype).encode())
            emit(str(tuple(t.shape)).encode())
            emit(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(obj, dict):
            emit(str(len(obj)).encode())
            for key in sorted(obj, key=repr):
                visit(key)
                visit(obj[key])
        elif isinstance(obj, (list, tuple)):
            emit(str(len(obj)).encode())
            for item in obj:
                visit(item)
        elif isinstance(obj, (float, int, str, bool)) or obj is None:
            emit(repr(obj).encode())
        else:
            raise TypeError(f"Unexpected training state field {type(obj)}")

    visit(value)
    return h.hexdigest()


def evaluate(checkpoint, archive_file):
    import numpy as np
    import torch
    from src.utils.checkpoint import load_matcher
    from tools.score_repvgg_ablation import pair_metrics, read_gray

    matcher = load_matcher(checkpoint, device="cuda:0", half=True)
    rows = []
    with torch.inference_mode(), ZipFile(archive_file) as archive:
        truth = sorted(PurePosixPath(n) for n in archive.namelist() if n.lower().endswith(".npy"))
        for path in [truth[len(truth) // 4], truth[len(truth) * 3 // 4]]:
            batch = {"image0": read_gray(archive, path.parent / "00.PNG"),
                     "image1": read_gray(archive, path.with_suffix(".PNG"))}
            matcher(batch)
            transform = np.load(io.BytesIO(archive.read(str(path))), allow_pickle=False)
            points0 = batch["mkpts0_f"].double().cpu().numpy()
            points1 = batch["mkpts1_f"].double().cpu().numpy()
            confidence = batch["mconf_f"].float().cpu().numpy()
            scored = pair_metrics(points0, points1, confidence, transform)
            raw = {k: batch[k] for k in ("mkpts0_f", "mkpts1_f", "mconf_f")}
            # The matcher can return zero thresholded points after only two training batches.
            # Uniformly sample both dense confidence maps to audit predictions in that case.
            for key in ("conf_matrix_0_to_1", "conf_matrix_1_to_0"):
                raw[key] = batch[key][0, ::32, ::32]
            rows.append(dict(pair=str(path), raw_sha256=digest_state(raw), matches=len(points0),
                             pre=scored[0], ncm=scored[1], success=scored[2], rmse_px=scored[3]))
    return rows


def validate_result(result, reference, expect_different, cross_gpu=False):
    identity = ["arm", "batch", "steps", "selection_sha256"]
    if cross_gpu:
        identity.append("numeric_runtime")
    else:
        identity.append("gpu")
    for key in identity:
        if result[key] != reference[key]:
            raise ValueError(f"Verification runs differ in {key}")
    stages = [("pretrain", 1), ("pretrain", 2), ("finetune", 1)]
    if any([(r["stage"], r["epoch"]) for r in receipt["epochs"]] != stages
           for receipt in (result, reference)):
        raise ValueError("Verification requires complete P1, P2 and F1 records")
    if expect_different:
        if result["seed"] == reference["seed"]:
            raise ValueError("--expect-different requires different seeds")
        if all(row["matcher_sha256"] == other["matcher_sha256"]
               for row, other in zip(result["epochs"], reference["epochs"])):
            raise ValueError("Changing the seed did not change the learned parameters")
    else:
        if result["seed"] != reference["seed"]:
            raise ValueError("Repeatability comparison requires the same seed")
        for row, other in zip(result["epochs"], reference["epochs"]):
            differences = [k for k in row.keys() | other.keys() if row.get(k) != other.get(k)]
            if differences:
                raise ValueError(f"{row['stage']} e{row['epoch']} differs in {differences}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", required=True, choices=(0, 1), type=int)
    cli.add_argument("--arm", required=True, choices=("a4_off", "a4_rank", "repvgg_rank", "lsnet_rank"))
    cli.add_argument("--batch", required=True, type=int)
    cli.add_argument("--steps", type=int, default=2)
    cli.add_argument("--seed", type=int, default=66)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--paths", type=Path)
    cli.add_argument("--config", type=Path)
    cli.add_argument("--compare", type=Path)
    cli.add_argument("--expect-different", action="store_true")
    cli.add_argument("--continuous", action="store_true")
    cli.add_argument("--cross-gpu", action="store_true",
                     help="allow comparison across physical cards with identical numeric runtimes")
    args = cli.parse_args()
    if min(args.batch, args.steps) < 1 or (args.expect_different and not args.compare):
        cli.error("Use positive batches and steps, and supply --compare with --expect-different")
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = load_paths(args.paths)
    settings = load_settings(paths, args.config)
    settings["seed"] = args.seed
    arm = spec(settings, args.arm, args.batch)
    if arm["teacher"]["ENABLED"]:
        # Exercise the actual cached-teacher ranking immediately in both short pilot epochs.
        arm["teacher"].update(START_EPOCH=0, RAMP_EPOCHS=1, STOP_EPOCH=2)
    targets = sorted(random.Random(66).sample(training_targets(paths["train_data_root"]),
                                               args.steps * args.batch))
    data = manifest(targets)
    card = query_card("--query-gpu=uuid", args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=card, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    from src.utils.reproducibility import configure_determinism, runtime_signature
    # Set cuBLAS before any torch CUDA use in the scoring process.
    configure_determinism()
    with TemporaryDirectory(prefix="pilot-", dir=out) as temp:
        root = Path(temp)
        paths = isolated_paths(paths, root, root / "checkpoints")
        write_yaml(root / "paths.yml", {"paths": paths})
        write_yaml(root / "train.yml", data)
        env = dict(os.environ, DGIM_PATHS_CONFIG=str(root / "paths.yml"))
        peaks = []
        checkpoints = []
        for stage, end in (("pretrain", 2), ("finetune", 1)):
            config = stage_config(settings, arm, "numeric", stage, end)
            write_yaml(root / f"{stage}.yml", config)
            ckpt_dir = Path(paths["checkpoint_dir"]) / args.arm / stage / "numeric"
            log = out / f"{stage}.txt"
            with log.open("wb") as stream:
                for epoch in ([end] if args.continuous else range(1, end + 1)):
                    command = [sys.executable, "-u", "train.py", "--config", str(root / f"{stage}.yml"),
                               "--paths", str(root / "paths.yml"), "--stage", stage,
                               "--stop-after-epoch", str(epoch), "--board-limit-gb", str(settings["board_limit_gb"])]
                    if epoch == 1 or args.continuous:
                        command += ["--fresh"]
                        if stage == "finetune":
                            command += ["--pretrained", str(checkpoints[-1])]
                    else:
                        command += ["--resume", str(archives(ckpt_dir)[epoch - 1])]
                    peak = run_limited(command, REPO, env, stream, args.gpu, settings["board_limit_gb"])
                    peaks.append(dict(stage=stage, through_epoch=epoch, peak_GB=peak))
                checkpoints.extend(archives(ckpt_dir)[i] for i in range(1, end + 1))
        import torch
        epochs = []
        for checkpoint in checkpoints:
            record = metadata(checkpoint)
            stage, epoch = record["stage"], record["epoch"]
            if stage == "finetune" and record["parent"] != str(checkpoints[1]):
                raise ValueError("Finetune did not start from P2")
            saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
            loss = epoch_losses(record)
            if not all(math.isfinite(v) for v in loss.values()) or record["step"] != epoch * args.steps:
                raise ValueError(f"Incomplete training at {stage} epoch {epoch}")
            if arm["teacher"]["ENABLED"] and stage == "pretrain" and (
                loss.get("guide/rank_constraints", 0) <= 0 or loss.get("loss_teacher", 0) <= 0
            ):
                raise ValueError(f"Teacher ranking produced no active constraints or loss at P{epoch}")
            rows = evaluate(checkpoint, paths["ablation_test_zip"])
            epochs.append(dict(stage=stage, epoch=epoch, step=record["step"],
                               first_batch_sha256=first_batch_signature(out / f"{stage}.txt", epoch),
                               matcher_sha256=digest_state(saved["state_dict"]),
                               optimizer_sha256=digest_state(saved["optimizer_states"]),
                               scheduler_sha256=digest_state(saved["lr_schedulers"]),
                               losses=loss, predictions=rows))
            del saved
    result = dict(arm=args.arm, gpu=args.gpu, batch=args.batch, steps=args.steps, seed=args.seed,
                  continuous=args.continuous, selection_sha256=data["selection_sha256"],
                  numeric_runtime=runtime_signature(torch.device("cuda:0")),
                  training_peaks=peaks, epochs=epochs)
    if args.compare:
        reference = json.loads(args.compare.read_text(encoding="utf-8"))
        try:
            validate_result(result, reference, args.expect_different, args.cross_gpu)
        except ValueError:
            atomic_json(out / "verification-failed.json", result)
            raise
        result["comparison"] = "different_seed_parameters_changed" if args.expect_different else "bitwise_identical"
    atomic_json(out / "verification.json", result)
    print(f"{args.arm} seed {args.seed} {result.get('comparison', 'reference')}; "
          f"P/F sampled training peaks {peaks} GB", flush=True)


if __name__ == "__main__":
    main()
