"""Score saved DGIM training epochs on a selected physical GPU and compare paired finetunes."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile, is_zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
METRICS = ("pairs", "pre", "ncm", "successes", "sr", "rmse_px")
BASELINE, GUIDED = "repvgg", "repvgg_dino"


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        name = f.name
    os.replace(name, path)


def digest(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def archive_digest(path):
    """Reuse the test ZIP hash across per-epoch CLI processes while the archive is unchanged."""
    from filelock import FileLock
    path = path.resolve()
    stat = path.stat()
    identifier = [str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    key = hashlib.sha256(str(path).encode()).hexdigest()
    user = str(os.getuid()) if hasattr(os, "getuid") else "local"
    cache = Path(tempfile.gettempdir()) / ("dgim-test-hashes-" + user) / (key + ".json")
    cache.parent.mkdir(mode=0o700, exist_ok=True)
    with FileLock(str(cache) + ".lock"):
        if cache.is_file():
            previous = json.loads(cache.read_text(encoding="utf-8"))
            if previous["archive"] == identifier:
                return previous["sha256"]
        sha = digest(path)
        after = path.stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise RuntimeError(f"Test archive changed during hashing: {path}")
        atomic_json(cache, {"archive":identifier, "sha256":sha})
        return sha


def metadata(path):
    import torch
    obj = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    config, run = obj["training_config"], obj["training_run"]
    trainer = config["TRAINER"]
    return dict(checkpoint=str(path.resolve()), run=run["run_name"], arm=trainer["EXP_NAME"],
                stage=run["stage"], epoch=int(obj["epoch"]) + 1, step=int(obj["global_step"]),
                batch=trainer["BATCH_SIZE"], optimizer=trainer["OPTIMIZER"], teacher=config["TEACHER"],
                input_size=config.get("DATASET", {}).get("MGDPT_IMG_RESIZE", 512),
                fine_study=config.get("DGIM", {}).get("FINE_STUDY", {}),
                no_grad_match=config.get("DGIM", {}).get("FINE", {}).get("NO_GRAD_MATCH", False),
                pair_order_sha256=run.get("pair_order_sha256"), pair_count=run.get("pair_count"),
                seed=trainer.get("SEED"), paired_augmentation=config.get("DATASET", {}).get("PAIRED_AUGMENTATION"),
                exposure_probability=config.get("DATASET", {}).get("EXPOSURE_PROBABILITY"),
                parent=run.get("initialization_checkpoint"), training_log_dir=run.get("log_dir"),
                backbone=config.get("DGIM", {}).get("BACKBONE_TYPE"), checkpoint_size=path.stat().st_size,
                checkpoint_mtime_ns=path.stat().st_mtime_ns)


def query_card(query, gpu=0):
    result = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), query, "--format=csv,noheader,nounits"], text=True)
    return result.strip()


def available_bytes(gpu=0):
    return int(query_card("--query-gpu=memory.free", gpu)) * 2 ** 20


def gpu_processes(gpu=0):
    """Return process memory and whether an older independently launched scorer has priority."""
    processes = {}
    prior_scorer = False
    for line in query_card("--query-compute-apps=pid,used_memory", gpu).splitlines():
        pid, memory = (x.strip() for x in line.split(","))
        if not pid.isdigit():
            continue
        if memory.isdigit():
            processes[int(pid)] = int(memory) * 2 ** 20
        try:
            args = (Path("/proc") / pid / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError):
            continue
        prior_scorer |= any(arg.endswith(b"/score_repvgg_ablation.py") or
                            b"/dgim-dec4-eval-" in arg for arg in args)
    return processes, prior_scorer


def worker(checkpoint, archive, output, diagnostics=False, physical_memory=False):
    # subprocess.run(timeout=...) can kill the CPU supervisor directly. A worker should release CUDA too.
    if sys.platform == "linux" and "DGIM_SCORE_PARENT" in os.environ:
        import ctypes
        import signal
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Could not register inference parent-death signal")
        if os.getppid() != int(os.environ["DGIM_SCORE_PARENT"]):
            raise SystemExit("Inference supervisor already exited")
    import torch
    from tools.score_repvgg_ablation import score
    from src.utils.reproducibility import configure_determinism
    configure_determinism()
    if not physical_memory:
        torch.cuda.set_per_process_memory_fraction((4e9 if diagnostics else 2.10e9) / torch.cuda.get_device_properties(0).total_memory)
    details = {} if diagnostics else None
    with ZipFile(archive) as z:
        truth = sorted(PurePosixPath(n) for n in z.namelist() if n.lower().endswith(".npy"))
        groups = Counter(p.parts[-4:-2] for p in truth)
        if len(set(truth)) != 890 or sorted(groups.values()) != [30,30,60,80,90]+[100]*6:
            raise ValueError("Expected 890 unique test pairs in the released 290 + 600 archive")
        scores = {"/".join(k): v for k, v in score(checkpoint, z, truth, details).items()}
    atomic_json(output, dict(groups=scores, metrics=dict(zip(METRICS, scores["ALL/ALL"])),
                             torch_reserved_GB=torch.cuda.max_memory_reserved()/1e9,
                             torch_allocated_GB=torch.cuda.max_memory_allocated()/1e9,
                             **({"diagnostics": details} if diagnostics else {})))


def inference_headroom(total_bytes, board_limit_gb):
    reserve = max(1.12e9, total_bytes - board_limit_gb * 1e9)
    return max(6e9, reserve + 5e9), reserve


def supervised(checkpoint, archive, gpu=0, diagnostics=False, board_limit_gb=28.85):
    from filelock import FileLock
    uuid = query_card("--query-gpu=uuid", gpu)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "DGIM_SCORE_PARENT": str(os.getpid())}
    total_bytes = int(query_card("--query-gpu=memory.total", gpu)) * 2 ** 20
    physical_memory = board_limit_gb is None
    if physical_memory:
        minimum_free, reserve = 0, 0
    elif diagnostics:
        minimum_free, reserve = inference_headroom(total_bytes, board_limit_gb)
    else:
        minimum_free, reserve = 3.55e9, 1.12e9
    gpu_lock = FileLock(str(Path(tempfile.gettempdir()) / f"dgim-epoch-score-gpu{gpu}.lock"))
    with tempfile.TemporaryDirectory(prefix="dgim-epoch-score-") as temp:
        result = Path(temp) / "worker.json"
        while True:
            # Historical batch-one FP16 inference peaked at 2.39 GB for RepVGG.
            while available_bytes(gpu) < minimum_free or gpu_processes(gpu)[1]:
                time.sleep(5)
            with gpu_lock:
                if available_bytes(gpu) < minimum_free or gpu_processes(gpu)[1]:
                    continue
                command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                           "--checkpoint", str(checkpoint), "--test-zip", str(archive), "--output", str(result)]
                if diagnostics:
                    command.append("--diagnostics")
                if physical_memory:
                    command.append("--worker-physical-memory")
                proc = subprocess.Popen(command, env=env)
                peak = 0
                board_peak = 0
                paused = False
                try:
                    while proc.poll() is None:
                        free = available_bytes(gpu)
                        board_peak = max(board_peak, total_bytes - free)
                        processes, prior_scorer = gpu_processes(gpu)
                        peak = max(peak, processes.get(proc.pid, 0))
                        if not physical_memory and peak > (5e9 if diagnostics else 2.75e9):
                            raise MemoryError(f"Checkpoint exceeded its inference process memory budget: {checkpoint}")
                        if free < reserve or prior_scorer:
                            paused = True
                            break
                        time.sleep(.4)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    code = proc.wait()
            if paused:
                print(f"Paused inference for another scorer or reserved memory on physical GPU {gpu}", flush=True)
                time.sleep(10)
                continue
            if code:
                if result.is_file():
                    error = json.loads(result.read_text()).get("cuda_out_of_memory")
                    if error is not None:
                        raise MemoryError(f"CUDA out of memory scoring {checkpoint} on GPU {gpu}: {error}")
                raise subprocess.CalledProcessError(code, proc.args)
            return {**json.loads(result.read_text()), "device":uuid, "physical_gpu":gpu,
                    "process_peak_GB":peak/1e9, "evaluation_board_peak_GB":board_peak/1e9}


def score_one(checkpoint, archive, output, test_sha=None, gpu=0, diagnostics=False, board_limit_gb=28.85):
    """Return a complete numeric record. Independent invocations serialize on each card."""
    from filelock import FileLock
    archive, checkpoint, output = map(Path, (archive, checkpoint, output))
    test_sha = test_sha or archive_digest(archive)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"):
        info = metadata(checkpoint)
        if output.exists():
            try:
                prior = json.loads(output.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                prior = {}
            if (prior.get("physical_gpu", 0) == gpu and prior.get("zip_sha256") == test_sha
                    and prior.get("metrics", {}).get("pairs") == 890 and (not diagnostics or "diagnostics" in prior)
                    and all(prior.get(k) == info[k] for k in ("checkpoint","checkpoint_size","checkpoint_mtime_ns"))):
                return prior
        weight_sha = digest(checkpoint)
        result = supervised(checkpoint, archive, gpu, diagnostics, board_limit_gb)
        if (checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns) != (
                info["checkpoint_size"], info["checkpoint_mtime_ns"]):
            raise RuntimeError(f"Checkpoint changed during evaluation: {checkpoint}")
        record = {**info, **result, "checkpoint_sha256":weight_sha, "zip_sha256":test_sha}
        atomic_json(output, record)
        print(f"{info['arm']} {info['stage']} epoch {info['epoch']}: {record['metrics']}", flush=True)
        return record


def switch_decision(records, saved_epochs, run_name):
    """Compare all available matched finetunes. Pre uses fractions and NCM uses point counts."""
    baseline, guided = (set(saved_epochs.get(arm, [])) for arm in (BASELINE, GUIDED))
    common = sorted(baseline & guided)
    scores = {}
    ambiguous = set()
    test_hashes = set()
    for r in records:
        if r["run"] != run_name or r["stage"] != "finetune" or r["arm"] not in (BASELINE, GUIDED):
            continue
        if r["epoch"] not in common or r["groups"]["ALL/ALL"][0] != 890:
            continue
        k = (r["arm"], r["epoch"])
        if k in scores and scores[k] != r["groups"]["ALL/ALL"]:
            ambiguous.add(r["epoch"])
        scores[k] = r["groups"]["ALL/ALL"]
        test_hashes.add(r.get("zip_sha256"))
    pending = [e for e in common if any((arm,e) not in scores for arm in (BASELINE, GUIDED))]
    worse = []
    for e in common:
        if e in pending or e in ambiguous:
            continue
        _, pre, ncm, *_ = scores[BASELINE,e]
        _, guided_pre, guided_ncm, *_ = scores[GUIDED,e]
        if ncm > 0 and (pre-guided_pre)*100 >= 5-1e-9 and guided_ncm <= .90*ncm+1e-9:
            worse.append(e)
    latest = max(guided, default=None)
    if len(common) < 2: reason = "insufficient_common_epochs"
    elif latest not in common: reason = "latest_teacher_epoch_unpaired"
    elif pending: reason = "awaiting_saved_checkpoint_scores"
    elif ambiguous: reason = "conflicting_checkpoint_versions"
    elif len(test_hashes) != 1 or None in test_hashes: reason = "test_archive_mismatch"
    elif latest not in worse: reason = "latest_common_epoch_not_degraded"
    elif 2*len(worse) <= len(common): reason = "no_strict_majority"
    else: reason = "majority_and_latest_degraded"
    return dict(switch_gpu1=reason=="majority_and_latest_degraded", reason=reason, run=run_name,
                common_epochs=common, pending_epochs=pending, worse_epochs=worse,
                latest_teacher_epoch=latest, latest_common_epoch=max(common, default=None),
                ambiguous_epochs=sorted(ambiguous), pre_drop_pp=5, ncm_drop_fraction=.10)


def discover(run_dir, checkpoint_dir, extra_roots, cache, errors=None):
    """Use named run directories, pointers and explicit backup roots. Verify metadata on CPU."""
    run_name = run_dir.name
    folders = [*checkpoint_dir.glob("*/*/" + run_name), run_dir]
    candidates = {p.resolve() for d in [*folders, *extra_roots] for p in d.rglob("*.ckpt")}
    for pointer in run_dir.glob("*/*-checkpoint.txt"):
        target = Path(pointer.read_text(encoding="utf-8").strip())
        if target.is_file():
            candidates.update(p.resolve() for p in target.parent.glob("*.ckpt"))
    items = []
    saved = {arm:set() for arm in (BASELINE,GUIDED)}
    for path in sorted(candidates):
        match = re.match(r"epoch=(\d+)",path.name)
        if path.parent.name == run_name and path.parent.parent.name == "finetune" and match:
            arm = path.parent.parent.parent.name
            if arm in saved:
                # A partially written or corrupt named file must not disappear from the denominator.
                saved[arm].add(int(match[1]))
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        key = (path,stat.st_size,stat.st_mtime_ns)
        if key not in cache:
            try:
                if not is_zipfile(path):
                    raise ValueError("Incomplete or invalid PyTorch checkpoint archive")
                cache[key] = metadata(path), None
            except Exception as exc:
                # Keep inspecting independent weights, including backups with different formats.
                cache[key] = None, {"phase":"metadata","detail":f"{type(exc).__name__}: {exc}",
                                    "checkpoint_size":stat.st_size, "checkpoint_mtime_ns":stat.st_mtime_ns}
        info, error = cache[key]
        if error:
            if errors is not None:
                errors[str(path)] = error
            continue
        if info["run"] != run_name:
            continue
        if info["stage"] == "finetune" and info["arm"] in saved:
            saved[info["arm"]].add(info["epoch"])
        items.append(info)
    def identity(x):
        return x["run"],x["arm"],x["stage"],x["epoch"],x["step"]
    archived={identity(info) for info in items if not Path(info["checkpoint"]).stem.startswith("last")}
    # Lightning's rolling last is another copy of the archived step in the same run.
    items = [info for info in items if not (Path(info["checkpoint"]).stem.startswith("last") and identity(info) in archived)]
    return sorted(items, key=lambda r:(r["epoch"],r["stage"],r["arm"],r["checkpoint"])), saved


def sweep(args):
    from filelock import FileLock
    from src.config.paths import load_paths
    run_dir = args.run_dir.resolve()
    paths_file = run_dir / "paths.yml"
    paths = load_paths(args.paths or (paths_file if paths_file.exists() else None))
    archive = args.test_zip or Path(paths["ablation_test_zip"])
    test_sha = archive_digest(archive)
    directory = args.output_dir or run_dir / "epoch_scores"
    directory.mkdir(parents=True, exist_ok=True)
    cache = {}
    scan_lock = FileLock(str(directory / ".scan.lock"))
    while True:
        with scan_lock:
            errors = {}
            inventory, saved = discover(run_dir, Path(paths["checkpoint_dir"]), args.checkpoint_root, cache, errors)
            atomic_json(directory / "inventory.json", inventory)
            reuse = []
            for path in args.reuse_results:
                if path.exists():
                    reuse.extend(json.loads(path.read_text(encoding="utf-8")))
            decisions = directory / "decision.json"
            ledger = directory / "results.json"
            by_path = {r["checkpoint"]: r for r in json.loads(ledger.read_text(encoding="utf-8"))} if ledger.exists() else {}
            by_path = {
                i["checkpoint"]: by_path[i["checkpoint"]] for i in inventory
                if i["checkpoint"] in by_path and by_path[i["checkpoint"]].get("zip_sha256") == test_sha
                and by_path[i["checkpoint"]].get("checkpoint_mtime_ns") == i["checkpoint_mtime_ns"]
                and by_path[i["checkpoint"]].get("checkpoint_size") == i["checkpoint_size"]
            }
            atomic_json(decisions, switch_decision(by_path.values(),saved,run_dir.name))
            for info in inventory:
                ckpt = Path(info["checkpoint"])
                # Source paths distinguish concurrent/versioned training archives. Canonical and
                # backup copies of the same checkpoint yield equal metrics in the paired decision.
                suffix = hashlib.sha256(str(ckpt).encode()).hexdigest()[:12]
                dest = directory / info["arm"] / info["stage"] / f"epoch{info['epoch']:03d}-{suffix}.json"
                result = by_path.get(info["checkpoint"])
                try:
                    if not result and dest.exists():
                        try:
                            result = json.loads(dest.read_text(encoding="utf-8"))
                        except json.JSONDecodeError:
                            result = None
                    if result and (result.get("zip_sha256"),result.get("checkpoint_size"),result.get("checkpoint_mtime_ns")) != (
                            test_sha, info["checkpoint_size"],info["checkpoint_mtime_ns"]):
                        result = None
                    if not result:
                        previous = next((r for r in reuse if r["zip_sha256"]==test_sha and r["groups"]["ALL/ALL"][0]==890
                                         and all(r[k]==info[k] for k in ("run","arm","stage","epoch","checkpoint"))),None)
                        if previous:
                            result = {**previous, **info, "metrics":dict(zip(METRICS,previous["groups"]["ALL/ALL"])),
                                      "checkpoint_sha256":digest(ckpt)}
                            atomic_json(dest,result)
                        elif info["epoch"] not in args.defer_epoch and not args.inventory_only:
                            result = score_one(ckpt,archive,dest,test_sha)
                except Exception as exc:
                    errors[str(ckpt)] = {"phase":"score","detail":f"{type(exc).__name__}: {exc}",
                                         "checkpoint_size":info["checkpoint_size"],
                                         "checkpoint_mtime_ns":info["checkpoint_mtime_ns"]}
                    print(f"Could not score {ckpt}: {exc}",file=sys.stderr,flush=True)
                    continue
                if result and result != by_path.get(info["checkpoint"]):
                    by_path[info["checkpoint"]] = result
                    atomic_json(ledger,list(by_path.values()))
            # Check for saves made while inference was running before publishing the majority verdict.
            _, saved = discover(run_dir, Path(paths["checkpoint_dir"]), args.checkpoint_root, cache, errors)
            atomic_json(ledger,list(by_path.values()))
            atomic_json(decisions, switch_decision(by_path.values(),saved,run_dir.name))
            atomic_json(directory / "errors.json",errors)
        if not args.watch:
            return
        time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path, help="One saved training checkpoint")
    mode.add_argument("--run-dir", type=Path, help="Training log directory for the run to enumerate")
    parser.add_argument("--output", type=Path, help="Single-checkpoint JSON result")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index for single-checkpoint scoring")
    parser.add_argument("--test-zip", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Run inventory, result files and decision")
    parser.add_argument("--checkpoint-root", type=Path, action="append", default=[], help="Additional directory to search recursively for the same run")
    parser.add_argument("--reuse-results", type=Path, action="append", default=[], help="Existing JSON list of full-archive scores")
    parser.add_argument("--defer-epoch", type=int, action="append", default=[], help="Only import scores for this epoch from the existing evaluator")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--inventory-only", action="store_true", help="Discover and import completed scores without GPU inference")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-physical-memory", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--diagnostics", action="store_true", help="collect threshold and candidate-quality metrics")
    args = parser.parse_args()
    if args.gpu < 0 or (args.run_dir and args.gpu != 0):
        parser.error("--gpu requires a nonnegative index; --run-dir uses physical GPU 0")
    if args.run_dir:
        sweep(args)
    elif not args.output:
        parser.error("--checkpoint requires --output")
    elif args.worker:
        import torch
        try:
            worker(args.checkpoint, args.test_zip, args.output, args.diagnostics, args.worker_physical_memory)
        except torch.cuda.OutOfMemoryError as exc:
            atomic_json(args.output, {"cuda_out_of_memory": str(exc)})
            raise
    else:
        from src.config.paths import load_paths
        archive = args.test_zip or Path(load_paths(args.paths)["ablation_test_zip"])
        score_one(args.checkpoint.resolve(),archive,args.output,gpu=args.gpu,diagnostics=args.diagnostics)


if __name__ == "__main__":
    main()
