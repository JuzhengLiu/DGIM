"""M06: pair-averaged soft precision with a true-peak retention constraint."""

import torch
import torch.nn.functional as F

from src.losses.lsnet_fine import _project


def precision_loss(scores, window, src, dst, data, threshold, cfg):
    # No gradient through labels or discrete selection. Each real predicted
    # window contributes its own best score, even below the inference cutoff.
    with torch.no_grad():
        pair = data["b_ids"][window]
        target, valid = _project(src.float(), data["T_0to1"][pair])
        correct = valid & ((target - dst.float()).square().sum(-1) <= 25.)
        index = torch.arange(len(data["T_0to1"]), device=pair.device)
        real = (index[:, None] == pair) & ~data["gt_mask"][window]
        true = real & correct
        count = true.sum(1)
        # Protect sparse pairs without treating the sampled number as a
        # full-image success threshold. Allow at most 5% loss on rich pairs.
        goal = 1. - (1. - cfg["coverage_target"]) * count.float().div(64.).clamp(max=1.)
    gate = torch.sigmoid((scores.float() - threshold) / cfg["gate_temperature"])
    accepted = (gate * true).sum(1)
    precision = accepted / (gate * real).sum(1).clamp_min(1e-6)
    coverage = accepted / count.clamp_min(1)
    usable = (count > 0).float()
    weights = usable / usable.sum().clamp_min(1)
    data.setdefault("guide_stats", {}).update(
        soft_precision=(precision.detach() * weights).sum(),
        true_retention=(coverage.detach() * weights).sum())
    return (weights * (cfg["precision_weight"] * (1. - precision) +
                       cfg["coverage_weight"] * F.relu(goal - coverage))).sum()
