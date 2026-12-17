"""D13 variants that protect good matches near the fine admission threshold."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .fine_geometry import _balanced, _mlp, _predict, _teacher_evidence, _window_targets
from .fine_refinement import _patches
from src.losses.lsnet_fine import _project


@torch.no_grad()
def _point_targets(data, pair, src, dst):
    projected, valid = _project(src.float(), data['T_0to1'][pair])
    return (projected - dst.float()).square().sum(1) <= 25., valid


class D13Rescue(nn.Module):
    def __init__(self, mode, threshold=.1):
        super().__init__()
        self.mode = mode
        self.cut = math.log(threshold / (1. - threshold))
        with torch.random.fork_rng(devices=[]):
            if mode == 'N04':
                self.window = _mlp(12)
            elif mode == 'N05':
                self.visual = _mlp(30)

    def forward(self, delta, logits, common, conf, b, i, j, pair, u, v, real, active, src, dst, data):
        if self.mode == 'N04':
            # Reuse M02's window statistics. A feasible window does not prove
            # the selected peak is right, so retain at least 65% of a veto.
            a, z = (f[b].float().mean(1) for f in data['study_windows'])
            c = conf[b].float()
            summary = torch.stack((c.amax(1).mean(1), c.amax(2).mean(1), c.sum((1, 2)) / c.shape[-1],
                                   a.norm(dim=1).log1p(), z.norm(dim=1).log1p(),
                                   F.cosine_similarity(a, z, dim=1)), 1)
            window = _predict(self.window, torch.cat((common, summary), 1))
            protection = .35 * (window * .5).tanh().clamp_min(0.)
            if self.training:
                good, defined = _window_targets(data, pair, u, v)
                valid = real & active & defined
                loss = _balanced(window, good, valid, pair, len(data['T_0to1']))
                data['study_aux'] = data['study_aux'] + .02 * loss
                data['guide_stats']['rescue_feasible'] = (valid & good).sum() / real.sum().clamp_min(1)
            return delta - delta.clamp_max(0.) * protection

        if self.mode == 'N08' and not (self.training and data.get('fine_strength', 0)):
            return delta

        # D13's adjusted log-odds relative to the deployed cutoff. This
        # selection mask is not a path for the network to change its targets.
        peak = common[:, 0].detach()
        margin = torch.logit(peak, eps=1e-6) - self.cut + delta.detach()
        if self.mode == 'N05':
            # Only score peaks within the maximum reach of the correction.
            # Both endpoint descriptors compete against their local context.
            band = (margin >= -.90) & (margin <= .45)
            left, right = data['study_windows']
            a, z = left[b, i].float(), right[b, j].float()
            ca, cz = left.float().mean(1)[b], right.float().mean(1)[b]
            visual = torch.stack((a.norm(dim=1).log1p(), z.norm(dim=1).log1p(),
                                  F.cosine_similarity(a, z), F.cosine_similarity(ca, cz),
                                  F.cosine_similarity(a, ca), F.cosine_similarity(z, cz)), 1)
            p, q, _ = _patches(conf, b, i, j)
            shape = torch.cat((p, q), 1) / peak[:, None].clamp_min(1e-6)
            score = _predict(self.visual, torch.cat((common, visual, shape), 1))
            if self.training:
                good, defined = _point_targets(data, pair, src, dst)
                valid = real & active & band & defined
                loss = _balanced(score, good, valid, pair, len(data['T_0to1']))
                data['study_aux'] = data['study_aux'] + .02 * loss
                data['guide_stats']['rescue_band'] = valid.sum() / real.sum().clamp_min(1)
            correction = torch.where(score > 0, .90, .45) * (score * .5).tanh()
            return delta + correction * band

        # N08. The teacher must beat spatially distinct distractors in both
        # directions. A correct fine point is still required independently.
        left, right, valid = _teacher_evidence(data, pair, u, v, percentiles=True)
        good, defined = _point_targets(data, pair, src, dst)
        trusted = valid & (torch.minimum(left, right) >= .75)
        at_risk = (torch.logit(peak, eps=1e-6) > self.cut) & (margin < .55)
        keep = trusted & real & active & defined & good & at_risk
        term = (F.softplus(-logits) * keep).sum() / keep.sum().clamp_min(1)
        data['study_teacher'] = data['study_teacher'] + .0025 * term
        data['guide_stats']['rescue_teacher'] = keep.sum() / real.sum().clamp_min(1)
        return delta
