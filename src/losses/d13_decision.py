"""D13 gate objectives. Only real, geometrically supported proposals contribute."""

import math

import torch
from torch.nn import functional as F


def decision_loss(mode, probability, delta, valid, good, pair, batch_size, threshold):
    # Keep the main correlation supervision unchanged. Optimize the predicted
    # log-odds correction, without directly inflating the original peaks.
    p = probability.detach().float()
    margin = torch.logit(p, eps=1e-6) - math.log(threshold / (1 - threshold)) + delta
    members = (torch.arange(batch_size, device=p.device)[:, None] == pair) & valid
    if mode in ('N06', 'T4'):
        original_true = members & good & (p > threshold)
        count = original_true.sum(1)
        gate = torch.sigmoid(margin / .15)
        retained = (original_true * gate).sum(1) / count.clamp_min(1)
        represented = (count > 0).float()
        weights = represented / represented.sum().clamp_min(1)
        stats = {'gate_retention': (weights * retained.detach()).sum()}
        if mode == 'T4':
            # Reduce recall pressure on pairs already passing many false peaks.
            # Stop the gate from minimizing this loss by admitting more errors.
            original_false = members & ~good & (p > threshold)
            false_retained = ((original_false * gate.detach()).sum(1)
                              / original_false.sum(1).clamp_min(1))
            stats['gate_false_retention'] = (weights * false_retained).sum()
            weights = weights * (1. - false_retained)
            stats['gate_weight'] = .08 * weights.sum()
        # A one-sided recall constraint on the D13 decision, independently
        # per pair. The original balanced correct/incorrect BCE stays active.
        loss = .08 * (weights * F.relu(.94 - retained)).sum()
    else:
        # Rank only proposals of similar raw confidence in the SAME image
        # pair. Bounded top-k avoids a quadratic all-proposals loss.
        cuts = p.new_tensor([threshold, .25, .50])
        bands = torch.bucketize(p.contiguous(), cuts, right=True)
        strata = torch.arange(4, device=p.device)[:, None] == bands
        masks = members[:, None] & strata[None]
        k = min(16, p.numel())
        def hard(mask, score):
            ix = score.detach().masked_fill(~mask, -torch.inf).topk(k, -1).indices
            return margin[ix], mask.gather(-1, ix)
        pos, pos_ok = hard(masks & good, -margin)
        neg, neg_ok = hard(masks & ~good, margin)
        legal = pos_ok[..., :, None] & neg_ok[..., None, :]
        terms = F.softplus(.35 + neg[..., None, :] - pos[..., :, None])
        count = legal.sum((-1, -2))
        per_band = (terms * legal).sum((-1, -2)) / count.clamp_min(1)
        active = count > 0
        per_pair = per_band.sum(1) / active.sum(1).clamp_min(1)
        loss = .012 * per_pair.sum() / active.any(1).sum().clamp_min(1)
        stats = {'gate_conflicts': count.sum(1).float().mean()}
    stats['gate_loss'] = loss.detach()
    return loss, stats
