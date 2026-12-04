"""Select teacher candidates on Expanded MRSI; report the reserved 290 pairs separately."""

import csv
import json
import os

SUBSETS = {"expanded600": ("expanded_MRSI_dataset/ALL", 600),
           "proposed290": ("proposed_test_dataset/ALL", 290), "all890": ("ALL/ALL", 890)}
METRICS = ("pre", "ncm", "sr", "rmse_px")
SIGNS = (1, 1, 1, -1)


def metrics_path(root, name, seed, tier, stage, epoch):
    suffix = "_deep" if tier == "deep" and stage == "finetune" else ""
    return root / f"{name}_s{seed}{suffix}" / "metrics" / f"{stage}-e{epoch:03d}.json"


def read_group(path, subset):
    key, expected = SUBSETS[subset]
    n, pre, ncm, _, sr, rmse = json.loads(path.read_text(encoding="utf-8"))["groups"][key]
    if n != expected:
        raise ValueError(f"Expected {expected} pairs in {path}: {key}")
    return pre, ncm, sr, rmse


def select(root, names, seed, epoch):
    """Four strict wins first; then most wins, worst rank, rank sum, precision and name."""
    def endpoint(name):
        return metrics_path(root, name, seed, "screen", "pretrain", epoch)

    control = read_group(endpoint("control"), "expanded600")
    values = {n: read_group(endpoint(n), "expanded600") for n in names if endpoint(n).exists()}
    def order(name):
        row = values[name]
        wins = sum(sign * (v - ref) > 0 for sign, v, ref in zip(SIGNS, row, control))
        ranks = [1 + sum(sign * other[i] > sign * row[i] for other in values.values())
                 for i, sign in enumerate(SIGNS)]
        return -wins, max(ranks), sum(ranks), -row[0], name
    return sorted(values, key=order)


def report(root, config):
    """Atomic snapshot of every *available* prespecified endpoint and its matched control."""
    rows = []
    for seed in config["seeds"] + config.get("reserve_seeds", []):
        for tier in ("screen", "deep"):
            for stage, epoch in config[tier].items():
                control = metrics_path(root, "control", seed, tier, stage, epoch)
                for name in [*config["primary"], *config["variants"]]:
                    path = metrics_path(root, name, seed, tier, stage, epoch)
                    if not path.is_file():
                        continue
                    for subset in SUBSETS:
                        vals = read_group(path, subset)
                        row = dict(candidate=name, seed=seed, schedule=tier, stage=stage, epoch=epoch,
                                   subset=subset, pairs=SUBSETS[subset][1], **dict(zip(METRICS, vals)))
                        if control.exists() and name != "control":
                            base = read_group(control, subset)
                            delta = [v - b for v, b in zip(vals, base)]
                            row.update(delta_pre_pp=100*delta[0], delta_ncm=delta[1],
                                       delta_sr_pp=100*delta[2], delta_rmse_px=delta[3],
                                       all_four_better=all(sign*d > 0 for sign,d in zip(SIGNS,delta)))
                        rows.append(row)
    fields = ["candidate", "seed", "schedule", "stage", "epoch", "subset", "pairs", *METRICS,
              "delta_pre_pp", "delta_ncm", "delta_sr_pp", "delta_rmse_px", "all_four_better"]
    pending = root / "comparison.csv.tmp"
    with pending.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(pending, root / "comparison.csv")
    successes = [r for r in rows if r["subset"] == "proposed290" and r.get("all_four_better")]
    text = ["筛选只用 Expanded MRSI 600 对的预训练固定末轮。下列结果使用独立的 290 对核验。",
            "四项均优要求 Pre、NCM、SR 严格高于同种子、同日程、同阶段的无教师对照，RMSE 严格降低。"]
    if successes:
        text += [f"{r['candidate']} seed {r['seed']} {r['schedule']} {r['stage']} epoch {r['epoch']}"
                 for r in successes]
    else:
        text.append("截至目前，独立 290 对上尚无已证实四项均优的配置。")
    pending = root / "comparison.txt.tmp"
    pending.write_text("\n".join(text) + "\n", encoding="utf-8")
    os.replace(pending, root / "comparison.txt")
