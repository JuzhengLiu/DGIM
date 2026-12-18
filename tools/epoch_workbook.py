"""Publish the completed per-epoch test results of one training run as Excel."""

import json
import os
import tempfile
from pathlib import Path

from filelock import FileLock
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from src.config.fine_study import FINE_TEACHERS, fine_teacher_strength


IDENTITY = ("实验", "阶段", "轮次")
METRICS = ("图像对数", "Pre", "NCM", "成功图对数", "SR", "RMSE (px)")
STAGES = {"pretrain": "预训练", "finetune": "微调"}
GUIDANCE_STATS = ("usable_fraction", "mean_weight_change", "trusted_fraction", "window_fraction",
                  "rank_constraints", "rank_fraction")
INTERVENTION_STATS = ("protected_pairs", "proposal_recall", "downweighted_fraction", "rescue_candidates",
                      "rescue_points", "rescue_loss", "occupied_tiles", "exposure_fraction")
FLOW_COUNTS = {
    "coarse_gt": "平均粗真值数",
    "coarse_top1_truth": "平均单向第一名粗真值数",
    "coarse_above_truth": "平均过阈值第一名粗真值数",
    "coarse_hits": "平均粗筛命中真值数",
    "fine_windows": "平均进入细匹配窗口数",
    "retained_windows": "平均产生细匹配输出的窗口数",
    "correct_5px": "平均最终正确点数 (≤5 px)",
    "kept_true": "保留正确点",
    "kept_false": "保留错误点",
    "removed_true": "误删正确点",
    "removed_false": "拦截错误点",
    "promoted_true": "新增正确点",
    "promoted_false": "新增错误点",
    "empty_windows": "离散无解窗",
    "empty_passed": "放行离散无解窗",
    "solvable_wrong": "放行有解但错峰窗",
    "offset_fixed": "亚像素错转对",
    "offset_broken": "亚像素对转错",
    "top3_recoverable": "前三峰可挽回",
    "top3_fixed": "改峰错转对",
    "top3_broken": "改峰对转错",
    "correct_tiles": "正确点覆盖格数 (16×16)",
    "low_errors": "置信度 <0.5 错误点",
    "ece4": "四档校准误差",
}
_published = {}
FINE_STATS = ("fine_aux", "fine_strength", "hard_peaks", "teacher_boost_fraction",
              "teacher_delta", "triplets", "triplet_active_fraction", "relation_centres",
              "quality_good", "quality_bad", "quality_changed_fraction",
              "geo_active", "geo_changed", "geo_pos", "geo_neg", "geo_teacher_fraction",
              "conflicts", "unilateral_fraction", "teacher_support", "changed_view_fraction",
              "sample_fraction", "min_sample_count", "soft_precision", "true_retention",
              "rank_recoverable", "rank_fixed", "rank_worsened", "rank_changed",
              "near_reachable", "affine_shift", "structure_gain",
              "rescue_feasible", "rescue_band", "rescue_teacher",
              "gate_retention", "gate_conflicts", "gate_loss",
              "gate_false_retention", "gate_weight", "geo_eligible_fraction", "geo_kl_grad",
              "geo_acceptance", "geo_student_px", "geo_proposal_px", "geo_gain_px")


def _sheet(book, name, headers, widths):
    sheet = book.create_sheet(name)
    sheet.append(headers)
    for col, width in enumerate(widths, 1):
        cell = sheet.cell(1, col)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="254966")
        sheet.column_dimensions[get_column_letter(col)].width = width
    sheet.freeze_panes = "D2"
    return sheet


def _signature(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _save(book, target):
    # Replacing the file on the same filesystem lets Linux readers finish on
    # their open inode while new readers see the complete, updated workbook.
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".xlsx", delete=False) as temp:
        staged = Path(temp.name)
    try:
        book.save(staged)
        os.replace(staged, target)
    finally:
        book.close()
        staged.unlink(missing_ok=True)


def _rows(record):
    stage, epoch = record["stage"], record["epoch"]
    prefix = (record["arm"], STAGES[stage], epoch)
    values = record["groups"]["ALL/ALL"]
    if len(values) != len(METRICS) or values[0] != 890:
        raise ValueError("Expected six aggregate metrics on all 890 test pairs")
    loss = record.get("epoch_losses", {})
    diagnostic = record.get("diagnostics", {})
    summary = (*prefix, *values, record.get("process_peak_GB"), record.get("training_peak_GB"),
               record.get("training_seconds"), record.get("evaluation_seconds"), loss.get("loss"),
               loss.get("loss_match"), loss.get("loss_teacher"), diagnostic.get("mean_matches"),
               diagnostic.get("pre_1px"), diagnostic.get("pre_3px"), diagnostic.get("coarse_recall"),
               *diagnostic.get("confidence_bin_precision", [None]*4),
               *(loss.get("guide/"+key) for key in GUIDANCE_STATS),
               *(loss.get(key) for key in ("loss_c", "loss_f", "loss_sub")),
               *(loss.get("guide/"+key) for key in INTERVENTION_STATS),
               *(diagnostic.get("mean_"+key) for key in FLOW_COUNTS),
               *(loss.get("guide/"+key) for key in FINE_STATS))
    details = []
    for label, values in sorted(record["groups"].items()):
        if label != "ALL/ALL":
            subset, group = label.split("/", 1)
            details.append((*prefix, subset, group, *values))
    teacher = record["teacher"]
    enabled = stage == "pretrain" and teacher["ENABLED"]
    study = record.get("fine_study", {})
    mode = study.get("MODE", "")
    strength = fine_teacher_strength(study, epoch - 1)
    name = teacher.get("MODE", "pointwise_cosine") if enabled else "关闭"
    if mode in FINE_TEACHERS and strength:
        name = "DINOv3 ConvNeXt-L " + mode
    config = (*prefix, record["run"], record["batch"], record["optimizer"],
              name, teacher["WEIGHT"] if enabled else None if mode in FINE_TEACHERS else 0,
              teacher.get("RAMP_EPOCHS") if enabled else None,
              teacher.get("STOP_EPOCH") if enabled else None,
              record.get("parent"), record["checkpoint"], record.get("checkpoint_sha256"),
              record["zip_sha256"], record.get("device"), record.get("backbone"),
              teacher.get("SHUFFLE") if enabled else None, teacher.get("START_EPOCH") if enabled else None,
              record.get("seed"), record.get("paired_augmentation"), record.get("exposure_probability"),
              teacher.get("PROTECT_FACTOR") if enabled and teacher.get("MODE") in
              ("decision_rank_protect", "decision_rank_sham") else None,
              teacher.get("RESCUE_WEIGHT") if enabled and teacher.get("MODE") == "decision_rank_rescue" else None,
              record.get("no_grad_match"), mode or None, strength if mode else None)
    return (record["arm"], stage != "pretrain", epoch), summary, details, config


def publish_epoch_workbook(root, required=None):
    """Rebuild from immutable score JSONs. Repeated calls never append duplicate rows."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / "epoch_metrics.xlsx"
    with FileLock(str(target) + ".lock"):
        sources = sorted((*root.glob("*/metrics/*.json"), *root.glob("scores/*/*.json")))
        expected = Path(required).resolve() if required is not None else None
        if expected is not None and expected not in sources:
            raise FileNotFoundError(f"Current epoch score missing from {root}: {expected}")
        signature = tuple((p, _signature(p)) for p in sources)
        if target.is_file() and _published.get(target) == (signature, _signature(target)):
            return target

        records, errors = [], {}
        for path in sources:
            try:
                records.append(_rows(json.loads(path.read_text(encoding="utf-8"))))
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                errors[path] = str(exc)
        records.sort(key=lambda row: row[0])
        book = Workbook()
        book.remove(book.active)
        quality = ("训练整卡峰值 (GB)", "训练秒数", "评测秒数", "总损失", "匹配损失", "教师损失",
                   "平均输出点数", "Pre ≤1px", "Pre ≤3px", "粗匹配召回", "置信度 [0,.25) Pre",
                   "置信度 [.25,.5) Pre", "置信度 [.5,.75) Pre", "置信度 [.75,1] Pre")
        extra = (*quality, *("guide/"+key for key in GUIDANCE_STATS), "粗匹配损失", "细匹配损失", "亚像素损失",
                 *("guide/"+key for key in INTERVENTION_STATS), *FLOW_COUNTS.values(),
                 *("guide/"+key for key in FINE_STATS))
        all_rows = _sheet(book, "逐轮结果", (*IDENTITY, *METRICS, "推理峰值显存 (GB)", *extra),
                          (30, 12, 10, 14, 13, 15, 14, 13, 14, 22, *([24]*len(extra))))
        groups = _sheet(book, "分组评测", (*IDENTITY, "数据集", "场景或模态", *METRICS),
                        (30, 12, 10, 28, 30, 14, 13, 15, 14, 13, 14))
        configs = _sheet(book, "训练与权重", (*IDENTITY, "运行名", "Batch", "优化器", "教师目标",
                         "教师权重上限", "Ramp 轮数", "Stop (0-based)", "初始化权重", "被测权重",
                         "权重 SHA-256", "测试集 SHA-256", "推理 GPU", "骨干", "打乱教师",
                         "Start (0-based)", "训练种子", "同样本同轮配对增强", "单侧曝光扰动概率",
                         "保护图对排序系数", "补救项峰值权重", "get_fine_match 禁用梯度",
                         "细匹配实验", "细匹配教师强度"),
                         (30, 12, 10, 42, 10, 14, 25, 16, 14, 18, 55, 55, 68, 68, 48, 20, 14, 18,
                          14, 24, 22, 20, 20, 30, 16, 22))
        for _, summary, details, config in records:
            all_rows.append(summary)
            for detail in details:
                groups.append(detail)
            configs.append(config)
        if errors:
            skipped = _sheet(book, "评测文件异常", ("评分文件", "错误信息"), (58, 66))
            skipped.freeze_panes = "A2"
            for path, error in errors.items():
                skipped.append((str(path.relative_to(root)), error))
        formats = {"Pre": "0.00%", "NCM": "#,##0.00", "SR": "0.00%", "RMSE (px)": "0.000",
                   "推理峰值显存 (GB)": "0.00", "训练整卡峰值 (GB)": "0.00",
                   **{name: "0.00%" for name in quality[7:]},
                   **{column: "#,##0.00" for column in FLOW_COUNTS.values()},
                   **{column: "0.00%" for column in ("guide/proposal_recall", "guide/downweighted_fraction",
                                                      "guide/exposure_fraction", "单侧曝光扰动概率")}}
        for sheet in book:
            sheet.auto_filter.ref = sheet.dimensions
            for header in sheet[1]:
                if header.value in formats:
                    for index in range(2, sheet.max_row + 1):
                        sheet.cell(index, header.column).number_format = formats[header.value]
        _save(book, target)
        if errors:
            _published.pop(target, None)
            if expected in errors:
                raise ValueError(f"Could not publish {expected}: {errors[expected]}")
        else:
            _published[target] = (signature, _signature(target))
        return target
