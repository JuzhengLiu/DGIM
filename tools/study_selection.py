"""Publish P20 results using the same fixed A1 F11 reference for all eight epochs."""
from collections import defaultdict
import json
from pathlib import Path

from filelock import FileLock
from openpyxl import Workbook

from tools.epoch_workbook import _save, _sheet
from tools.score_training_epochs import atomic_json


def rank_record(r, settings):
    m, ref, units = r["metrics"], settings["reference"], settings["cost_per_point"]
    gap = 100 * (m["pre"] - ref["pre"])
    penalties = [max(0., ref[k] - m[k]) / units[k] for k in ("ncm", "successes")]
    penalties.append(max(0., m["rmse_px"] - ref["rmse_px"]) / units["rmse_px"])
    return {"arm": r["arm"], "epoch": r["epoch"], **m, "qualified": gap > 0 and not any(penalties),
            "score": gap - sum(penalties), "checkpoint": r["checkpoint"]}


def choose(records):
    return max(records, key=lambda r: (r["qualified"], r["score"], r["pre"], r["successes"],
                                        r["ncm"], -r["rmse_px"], -r["epoch"]))


def publish_selection(root, settings):
    """A shared lock lets each concurrent finisher incorporate the other's rows."""
    root = Path(root)
    with FileLock(str(root / ".selection.lock")):
        groups = defaultdict(list)
        for path in sorted(root.glob("gpu[01]/*/metrics/finetune-e*.json")):
            r = json.loads(path.read_bytes())
            # Scoring publishes metrics first, then the queue attaches the loss.
            if "epoch_losses" in r:
                groups[r["arm"]].append(rank_record(r, settings))
        best = {arm: choose(rows) for arm, rows in groups.items()}
        peak = {arm: max(rows, key=lambda x: x["pre"]) for arm, rows in groups.items()}
        atomic_json(root / "best_epochs.json",
                    {"settings": settings, "best": best, "peak_pre": peak, "overall": choose(best.values())})
        book = Workbook()
        book.remove(book.active)
        for name, rows in (("综合最佳", best.values()), ("最高 Pre", peak.values()),
                           ("全部轮次", [v for group in groups.values() for v in group])):
            sheet = _sheet(book, name, ("实验", "轮次", "达到综合目标", "综合分", "Pre", "平均正确数",
                                        "成功图对", "SR", "RMSE", "权重文件"),
                           (12, 10, 18, 15, 14, 15, 14, 14, 13, 100))
            if name == "综合最佳":
                rows = sorted(rows, key=lambda x: (x["qualified"], x["score"], x["pre"]), reverse=True)
            for item in rows:
                sheet.append([item[key] for key in ("arm", "epoch", "qualified", "score", "pre", "ncm",
                                                    "successes", "sr", "rmse_px", "checkpoint")])
                for col in (4, 5, 6, 8, 9):
                    sheet.cell(sheet.max_row, col).number_format = "0.000%" if col in (5, 8) else "0.0000"
            sheet.auto_filter.ref = sheet.dimensions
        _save(book, root / "best_epochs.xlsx")
