"""Score one ablation arm's final pretrain and finetune matchers, then update a shared workbook."""

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import cv2
from filelock import FileLock
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.config.paths import load_paths
from src.dgim.utils.fine_diagnostics import FINE_COUNTS, fine_diagnostics
from src.utils.checkpoint import load_matcher
from src.utils.reproducibility import configure_determinism


ARMS = {"baseline": "repvgg", "dino": "repvgg_dino"}
LOSS_NAMES = ("loss", "loss_match", "loss_c", "loss_f", "loss_sub", "loss_teacher")
METRICS = ("图对数", "Pre", "NCM", "成功图对数", "SR", "RMSE (px)")
HEADERS = {
    "全集对照": ("训练组", "阶段", "轮次", *METRICS),
    "分组评测": ("训练组", "阶段", "轮次", "数据集", "场景或模态", *METRICS),
    "逐轮损失": ("训练组", "阶段", "轮次", "TensorBoard step", *LOSS_NAMES),
    "训练配置": ("训练组", "阶段", "轮次", "优化器", "学习率", "权重衰减", "batch",
                 "梯度累积", "精度", "warmup轮数", "衰减轮次", "学习率衰减倍数", "随机种子",
                 "本阶段启用教师", "教师峰值权重", "教师ramp", "教师stop (0-based)",
                 "初始化权重", "被测权重", "测试集 SHA-256"),
}


def pair_metrics(points0, points1, confidence, transform, diagnostic=None, *, detailed=False):
    """Forward reprojection on the reference-to-target homography in the released archive."""
    if len(points0) > 4096:
        top = np.argsort(-confidence, kind="stable")[:4096]
        points0, points1, confidence = points0[top], points1[top], confidence[top]
    projected = np.column_stack((points0, np.ones(len(points0)))) @ transform.T
    valid = np.isfinite(projected).all(axis=1) & (np.abs(projected[:, 2]) > 1e-10)
    squared = np.full(len(points0), np.inf)
    squared[valid] = ((projected[valid, :2] / projected[valid, 2:3] - points1[valid]) ** 2).sum(axis=1)
    correct = squared <= 25
    ncm = int(correct.sum())
    success = ncm >= 20
    precision = ncm / len(points0) if len(points0) else 0.0
    rmse = float(np.sqrt(squared[correct].mean())) if success else 10.0
    if diagnostic is not None:
        diagnostic.update(matches=len(points0), correct_1px=int((squared <= 1).sum()),
                          correct_3px=int((squared <= 9).sum()), correct_5px=ncm)
        bins = np.digitize(confidence, [.25, .50, .75])
        diagnostic["confidence_counts"] = np.bincount(bins, minlength=4).tolist()
        diagnostic["confidence_correct"] = np.bincount(bins[correct], minlength=4).tolist()
        if detailed:
            # A sorted bit per prediction is enough to compare common top-K
            # coverage later, without writing any images or coordinates.
            by_score = correct[np.argsort(-confidence, kind="stable")]
            tiles = np.floor(points0[correct] / 32).clip(0, 15).astype(np.int32)
            diagnostic.update(
                sorted_inliers_b64=base64.b64encode(np.packbits(by_score)).decode("ascii"),
                rmse_px=rmse, correct_tiles=int(np.unique(tiles[:, 0] + 16 * tiles[:, 1]).size),
                low_errors=int(((confidence < .5) & ~correct).sum()),
                confidence_sum=np.bincount(bins, weights=confidence, minlength=4).tolist())
    return precision, ncm, int(success), rmse


def summarize(rows):
    precision, ncm, success, rmse = np.mean(rows, axis=0).tolist()
    return [len(rows), precision, ncm, sum(row[2] for row in rows), success, rmse]


def read_gray(archive, path, size=512):
    color = cv2.imdecode(np.frombuffer(archive.read(str(path)), np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    if gray.shape != (512, 512):
        raise ValueError(f"Expected a 512 x 512 test image: {path}")
    if size != 512:
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(gray).float().div_(255)[None, None].to("cuda:0", dtype=torch.float16)


def coarse_truth(batch, transform):
    """Union of both rounded, in-bounds homography maps in resized image coordinates."""
    if "scale0" in batch:
        source, target = (np.diag([*batch[f"scale{i}"][0].tolist(), 1.]) for i in (0, 1))
        transform = np.linalg.inv(target) @ transform @ source
    h0, w0 = batch["hw0_c"]
    h1, w1 = batch["hw1_c"]
    stride = batch["hw0_i"][0] // h0
    def warp(h, w, dest_h, dest_w, matrix):
        y, x = np.indices((h, w)).reshape(2, -1)
        homogeneous = np.stack((x*stride, y*stride, np.ones(len(x))), 1) @ matrix.T
        valid = np.isfinite(homogeneous).all(1) & (np.abs(homogeneous[:, 2]) > 1e-10)
        index = np.flatnonzero(valid)
        xy = np.rint(homogeneous[valid, :2] / (stride * homogeneous[valid, 2:3]))
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < dest_w) & (xy[:, 1] >= 0) & (xy[:, 1] < dest_h)
        xy = xy[inside].astype(np.int64)
        return index[inside], xy[:, 0] + dest_w*xy[:, 1]
    i, j = warp(h0, w0, h1, w1, transform)
    rj, ri = warp(h1, w1, h0, w0, np.linalg.inv(transform))
    gt = np.union1d(i*(h1*w1)+j, ri*(h1*w1)+rj)
    if 'mask0' in batch:
        m0 = batch['mask0'][0].flatten().cpu().numpy()
        m1 = batch['mask1'][0].flatten().cpu().numpy()
        gt = gt[m0[gt // (h1*w1)] & m1[gt % (h1*w1)]]
    return gt


def coarse_recall_counts(batch, transform):
    gt = coarse_truth(batch, transform)
    h1, w1 = batch['hw1_c']
    pred = batch["i_ids"].cpu().numpy() * (h1*w1) + batch["j_ids"].cpu().numpy()
    return int(np.intersect1d(gt, pred).size), int(gt.size)


def matching_diagnostics(batch, transform, threshold):
    gt = coarse_truth(batch, transform)
    n1 = int(np.prod(batch['hw1_c']))
    forward = batch['conf_matrix_0_to_1'][0]
    reverse = batch['conf_matrix_1_to_0'][0]
    i, j = (torch.as_tensor(ids, device=forward.device) for ids in divmod(gt, n1))
    f, r = forward[i,j], reverse[i,j]
    top0, top1 = f == forward.amax(1)[i], r == reverse.amax(0)[j]
    above = (top0 & (f > threshold)) | (top1 & (r > threshold))
    predicted = batch['i_ids'].cpu().numpy()*n1 + batch['j_ids'].cpu().numpy()
    return dict(coarse_gt=len(gt), coarse_top1_truth=int((top0 | top1).sum()),
                coarse_above_truth=int(above.sum()), coarse_hits=int(np.intersect1d(gt, predicted).size),
                fine_windows=int(predicted.size), retained_windows=int(batch.get('retained_windows',0)))


@torch.inference_mode()
def score(checkpoint, archive, truth, diagnostics=None):
    configure_determinism()
    matcher = load_matcher(checkpoint, device="cuda:0", half=True)
    size = matcher.training_image_size
    groups = defaultdict(list)
    previous = None
    for path in truth:
        subset, group = path.parts[-4:-2]
        if path.parent != previous:
            reference = read_gray(archive, path.parent / "00.PNG", size)
            previous = path.parent
        batch = {"image0": reference, "image1": read_gray(archive, path.with_suffix(".PNG"), size),
                 "count_fine_windows": diagnostics is not None}
        if size != 512:
            # DGIM applies these factors to both subpixel endpoints, as in
            # training. All test errors and the 5 px cutoff stay at 512.
            batch["scale0"] = batch["scale1"] = torch.full((1, 2), 512 / size, device=reference.device)
        matcher(batch)
        transform = np.load(io.BytesIO(archive.read(str(path))), allow_pickle=False)
        diagnostic = {} if diagnostics is not None else None
        result = pair_metrics(batch["mkpts0_f"].double().cpu().numpy(),
                              batch["mkpts1_f"].double().cpu().numpy(),
                              batch["mconf_f"].float().cpu().numpy(),
                              transform, diagnostic, detailed="fine_trace" in batch)
        if diagnostics is not None:
            diagnostic.update(matching_diagnostics(batch, transform, matcher.coarse_matching.thr))
            diagnostic.update(fine_diagnostics(batch, transform))
            diagnostics.setdefault("per_pair", {})[str(path)] = diagnostic
        groups[subset, group].append(result)
        groups[subset, "ALL"].append(result)
        groups["ALL", "ALL"].append(result)
    if diagnostics is not None:
        pairs = list(diagnostics["per_pair"].values())
        for key in ("matches", "coarse_gt", "coarse_top1_truth", "coarse_above_truth", "coarse_hits",
                    "fine_windows", "retained_windows", "correct_5px"):
            diagnostics["mean_"+key] = float(np.mean([p[key] for p in pairs]))
        for threshold in (1, 3):
            diagnostics[f"pre_{threshold}px"] = float(np.mean([
                p[f"correct_{threshold}px"] / max(p["matches"], 1) for p in pairs]))
        valid = sum(p["coarse_gt"] for p in pairs)
        diagnostics["coarse_recall"] = sum(p["coarse_hits"] for p in pairs) / max(valid, 1)
        counts = np.sum([p["confidence_counts"] for p in pairs], axis=0)
        wins = np.sum([p["confidence_correct"] for p in pairs], axis=0)
        diagnostics["confidence_bin_precision"] = [float(n/d) if d else None for n,d in zip(wins, counts)]
        if FINE_COUNTS[0] in pairs[0]:
            for key in (*FINE_COUNTS, "correct_tiles", "low_errors"):
                diagnostics["mean_" + key] = float(np.mean([p[key] for p in pairs]))
            sums = np.sum([p["confidence_sum"] for p in pairs], axis=0)
            diagnostics["mean_ece4"] = float(np.abs(wins - sums).sum() / max(counts.sum(), 1))
    return {group: summarize(rows) for group, rows in groups.items()}


def epoch_losses(log_dir, final_epoch):
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0}).Reload()
    epoch_at = {event.step: int(event.value) + 1 for event in events.Scalars("epoch")}
    metrics = [{event.step: event.value for event in events.Scalars("train/epoch_" + name)}
               for name in LOSS_NAMES]
    rows = []
    for step in sorted(metrics[0]):
        epoch = epoch_at[step]
        if epoch <= final_epoch:
            rows.append([epoch, step, *(values[step] for values in metrics)])
    if [row[0] for row in rows] != list(range(1, final_epoch + 1)):
        raise ValueError(f"Incomplete epoch loss records through epoch {final_epoch}: {log_dir}")
    return rows


def record_stage(tables, experiment, stage, run_dir, paths, checkpoint, archive, truth, test_sha):
    meta = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    train = meta["training_config"]["TRAINER"]
    teacher = meta["training_config"]["TEACHER"]
    run = meta["training_run"]
    epoch = int(meta["epoch"]) + 1
    if (run["run_name"], run["stage"], train["EXP_NAME"], epoch) != (
        run_dir.name, stage, experiment, train["MAX_EPOCHS"]
    ):
        raise ValueError(f"Expected the final {experiment}/{stage} checkpoint for {run_dir.name}: {checkpoint}")
    log_dir = Path(paths["log_dir"]) / experiment / stage / run_dir.name / Path(run["log_dir"]).name
    prefix = [experiment, stage, epoch]
    active = stage == "pretrain" and teacher["ENABLED"] and teacher["WEIGHT"] > 0
    tables["训练配置"].append(prefix + [
        train["OPTIMIZER"], train["LR"], train[f"{train['OPTIMIZER'].upper()}_DECAY"], train["BATCH_SIZE"],
        train["ACCUMULATE_GRAD_BATCHES"], train["PRECISION"], train["WARMUP_EPOCHS"],
        ", ".join(map(str, train["MILESTONES"])), train["MSLR_GAMMA"], train["SEED"], active,
        teacher["WEIGHT"] if active else 0, teacher["RAMP_EPOCHS"] if active else None,
        teacher["STOP_EPOCH"] if active else None, run["initialization_checkpoint"], str(checkpoint), test_sha,
    ])
    del meta
    tables["逐轮损失"].extend([[experiment, stage, *row] for row in epoch_losses(log_dir, epoch)])
    summaries = score(checkpoint, archive, truth)
    total = summaries.pop(("ALL", "ALL"))
    tables["全集对照"].append(prefix + total)
    for (subset, group), values in sorted(summaries.items()):
        tables["分组评测"].append(prefix + [subset, group] + values)
    print(f"{experiment}/{stage} epoch {epoch}: Pre={total[1]:.2%}, NCM={total[2]:.2f}, "
          f"SR={total[4]:.2%}, RMSE={total[5]:.3f}", flush=True)


def write_sheet(book, name, rows):
    sheet = book.create_sheet(name)
    header = HEADERS[name]
    sheet.append(header)
    for row in sorted(rows, key=lambda r: (r[0], r[1] != "pretrain", r[2])):
        sheet.append(row)
    sheet.freeze_panes = "D2"
    sheet.auto_filter.ref = sheet.dimensions
    for col, key in enumerate(header, start=1):
        title = sheet.cell(1, col)
        title.font = Font(bold=True, color="FFFFFF")
        title.fill = PatternFill("solid", fgColor="254966")
        width = max([len(key) * 2, *(len(str(row[col - 1] or "")) for row in rows)])
        sheet.column_dimensions[get_column_letter(col)].width = min(48, max(13, width + 2))
        if key in ("Pre", "SR"):
            for index in range(2, sheet.max_row + 1):
                sheet.cell(index, col).number_format = "0.00%"


def save_arm(run_dir, experiment, tables):
    """Replace this arm atomically; the other GPU may finish at the same time."""
    target = run_dir / "comparison.xlsx"
    with FileLock(str(run_dir / ".comparison.lock")):
        combined = {name: list(rows) for name, rows in tables.items()}
        if target.exists():
            prior = load_workbook(target, read_only=True)
            try:
                for name, rows in combined.items():
                    other = [r for r in prior[name].iter_rows(min_row=2, values_only=True) if r[0] != experiment]
                    if name == "训练配置" and any(r[-1] != rows[0][-1] for r in other):
                        raise ValueError("The two ablation arms used different test archives.")
                    rows.extend(other)
            finally:
                prior.close()
        book = Workbook()
        book.remove(book.active)
        for name, rows in combined.items():
            write_sheet(book, name, rows)
        temporary = target.with_suffix(".tmp")
        book.save(temporary)
        os.replace(temporary, target)
    print(f"Saved {target}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--arm", choices=ARMS, required=True)
    for stage in ("pretrain", "finetune"):
        cli.add_argument(f"--{stage}-checkpoint", type=Path)
    args = cli.parse_args()
    run_dir = args.run_dir.resolve()
    experiment = ARMS[args.arm]
    paths = load_paths(run_dir / "paths.yml")
    test_zip = Path(paths["ablation_test_zip"])
    digest = hashlib.sha256()
    with test_zip.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    tables = {name: [] for name in HEADERS}
    cv2.setNumThreads(1)
    with ZipFile(test_zip) as archive:
        truth = sorted(PurePosixPath(n) for n in archive.namelist() if n.lower().endswith(".npy"))
        layout = Counter(path.parts[-4:-2] for path in truth)
        if len(set(truth)) != 890 or sorted(layout.values()) != [30, 30, 60, 80, 90] + [100] * 6:
            raise ValueError(f"Expected the released 290 + 600 test pairs in {test_zip}; found {layout}")
        for stage in ("pretrain", "finetune"):
            checkpoint = getattr(args, stage + "_checkpoint")
            if checkpoint is None:
                pointer = run_dir / experiment / f"{stage}-checkpoint.txt"
                checkpoint = Path(pointer.read_text(encoding="utf-8").strip())
            record_stage(tables, experiment, stage, run_dir, paths, checkpoint, archive, truth, digest.hexdigest())
    save_arm(run_dir, experiment, tables)


if __name__ == "__main__":
    main()
