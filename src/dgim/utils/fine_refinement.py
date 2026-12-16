"""Independent P20 fine-tuning variants. Geometry is used only for supervision."""

import torch
from torch import nn
import torch.nn.functional as F


def _xy(ids, width):
    return torch.stack((ids % width, ids // width), -1)


def _scale(data, side, pairs):
    stride = data['hw0_i'][0] / data['hw0_f'][0]
    key = f'scale{side}'
    if key in data:
        return stride * data[key][pairs].float()
    return torch.full((len(pairs), 2), stride, device=pairs.device, dtype=torch.float32)


def _project(xy, transform):
    p = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)
    q = p @ transform.float().transpose(-1, -2)
    valid = q[..., 2].abs() > 1e-7
    return q[..., :2] / q[..., 2:].masked_fill(~valid[..., None], 1), valid


def _patches(conf, windows, i, j):
    """Both 3x3 correlation slices at a fixed keypoint in the opposite view."""
    offsets = torch.arange(9, device=i.device)
    delta = _xy(offsets, 3) - 1

    def around(p):
        xy = _xy(p, 5).unsqueeze(-2) + delta
        ok = ((xy >= 0) & (xy < 5)).all(-1)
        return (xy[..., 0] + 5 * xy[..., 1]).clamp(0, 24), ok

    pi, vi = around(i)
    pj, vj = around(j)
    a = conf[windows[..., None], pi, j[..., None]].float() * vi
    b = conf[windows[..., None], i[..., None], pj].float() * vj
    return a, b, delta.float()


def _head(inputs, outputs):
    with torch.random.fork_rng(devices=[]):
        net = nn.Sequential(nn.Linear(inputs, 48), nn.SiLU(), nn.Linear(48, outputs))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class FineRefinement(nn.Module):
    def __init__(self, study, dim_f):
        super().__init__()
        mode = study['mode']
        if mode == 'M03':
            self.rank_weight = study.get('rank_weight', 0.05)
            self.rerank = _head(2 * dim_f + 18, 1)
            # Suppress a peak's immediate neighbours in the joint 4-D lattice.
            idx = torch.arange(625)
            coords = torch.cat((_xy(idx // 25, 5), _xy(idx % 25, 5)), dim=1)
            near = (coords[:, None] - coords[None]).abs().amax(2) <= 1
            self.register_buffer('near', near, persistent=False)
        elif mode == 'M08':
            self.offset_weight = study.get('offset_weight', 0.03)
            self.correction = _head(2 * (9 + 2 + 2), 4)
        elif mode == 'M10':
            self.structure_weight = nn.Parameter(torch.zeros(()))

    def select(self, conf, f0, f1, data, threshold):
        """M03. Change the winning location, keeping the original admission rule."""
        with torch.no_grad():
            peak, first = conf.flatten(1).max(1)
            win = torch.where(peak > threshold)[0]
            values = conf[win].flatten(1)
            ids = [first[win]]
            for _ in range(2):
                values = values.masked_fill(self.near[ids[-1]], -1.)
                ids.append(values.argmax(1))
            ids = torch.stack(ids, dim=1)
            i, j = ids // 25, ids % 25
            k = win[:, None]
            prob = conf[k, i, j].float()
            a, b, _ = _patches(conf, k, i, j)
        # Separating the discrete proposal from the trainable score keeps the
        # primary dual-softmax supervision unchanged.
        x = torch.cat((f0[k, i], f1[k, j], a, b), dim=2).to(self.rerank[0].weight.dtype)
        score = prob.clamp_min(1e-7).log() + 2. * self.rerank(x).squeeze(-1).float().tanh()
        # Never admit a below-threshold point solely because of the reranker.
        picked = score.detach().masked_fill(prob <= threshold, -torch.inf).argmax(1)
        row = torch.arange(len(win), device=conf.device)
        if self.training:
            good, active = self._truth(win, i, j, data)
            active &= good.any(1) & ~good.all(1)
            positive = score.masked_fill(~good, -1.e4).logsumexp(1)
            rank = score.logsumexp(1) - positive
            data['study_aux'] = self.rank_weight * (active * rank).sum() / active.sum().clamp_min(1)
            pred = ~data['gt_mask'][win]
            changed = good[row, picked]
            den = pred.sum().clamp_min(1)
            data.setdefault('guide_stats', {}).update(
                rank_recoverable=(pred & ~good[:, 0] & (good & (prob > threshold)).any(1)).sum() / den,
                rank_fixed=(pred & ~good[:, 0] & changed).sum() / den,
                rank_worsened=(pred & good[:, 0] & ~changed).sum() / den,
                rank_changed=(pred & (picked != 0)).sum() / den)
        return win, i[row, picked], j[row, picked], prob[row, picked].to(conf.dtype)

    @staticmethod
    @torch.no_grad()
    def _truth(win, i, j, data):
        pairs = data['b_ids'][win]
        stride = data['hw0_f'][0] // data['hw0_c'][0]

        def positions(side, proposal, ids):
            h, w = data[f'hw{side}_c']
            center = _xy(data[ids][win], w) * stride
            loc = center[:, None] + _xy(proposal, 5) - 2
            x, y = loc.unbind(-1)
            valid = (x >= 0) & (x < w * stride) & (y >= 0) & (y < h * stride)
            if f'mask{side}' in data:
                valid &= data[f'mask{side}'][pairs[:, None], (y // stride).clamp(0, h - 1),
                                               (x // stride).clamp(0, w - 1)]
            return loc * _scale(data, side, pairs)[:, None], valid

        src, left = positions(0, i, 'i_ids')
        dst, right = positions(1, j, 'j_ids')
        gt, valid = _project(src, data['T_0to1'][pairs])
        correct = (gt - dst).square().sum(-1) <= 25.
        return correct & valid & left & right, ~data['gt_mask'][win]

    def offset(self, logits, conf, windows, i, j):
        """M08. Apply the learned bilateral correction before the existing tanh."""
        a, b, delta = _patches(conf, windows, i, j)

        def features(patch):
            p = patch / patch.sum(1, keepdim=True).clamp_min(1.e-7)
            mean = p @ delta
            var = (p @ delta.square() - mean.square()).clamp_min(0.)
            return torch.cat((p, mean, var), 1)

        x = torch.cat((features(a), features(b)), 1)
        return logits + self.correction(x.to(self.correction[0].weight.dtype))

    def offset_loss(self, src, dst, windows, data):
        pairs = data['b_ids'][windows]
        with torch.autocast(device_type=src.device.type, enabled=False):
            t = data['T_0to1'][pairs]
            gt, v0 = _project(src.float()[:, None], t)
            back, v1 = _project(dst.float()[:, None], data['T_1to0'][pairs])
            forward = (gt[:, 0] - dst).square().sum(1)
            reverse = (back[:, 0] - src).square().sum(1)
            with torch.no_grad():
                # Test reachability by projecting a 3x3 lattice in the source
                # subpixel box onto the allowed continuous target box.
                s0, s1 = _scale(data, 0, pairs), _scale(data, 1, pairs)
                src_center = (src / s0).round()
                dst_center = (dst / s1).round() * s1
                probes = (_xy(torch.arange(9, device=src.device), 3) - 1) * 0.5
                test, visible = _project((src_center[:, None] + probes) * s0[:, None], t)
                gap = ((test - dst_center[:, None]).abs() - .5 * s1[:, None]).clamp_min(0.)
                reachable = ((gap.square().sum(2) <= 25.) & visible).any(1)
                valid = v0[:, 0] & v1[:, 0] & ~data['gt_mask'][windows]
                inside = valid & (forward <= 25.)
                near = valid & (forward > 25.) & (forward <= 49.) & reachable
            distance = ((1. + forward).sqrt() + (1. + reverse).sqrt()) * 0.5 - 1.
            core = distance[inside].sum() / inside.sum().clamp_min(1)
            edge = distance[near].sum() / near.sum().clamp_min(1)
            data['study_aux'] = self.offset_weight * (core + .25 * edge)
            data.setdefault('guide_stats', {})['near_reachable'] = near.sum().float()

    @staticmethod
    def warp_target(centers, windows, j, sub, scale, data):
        """M09. Transform both the target centre and the within-cell residual."""
        affine = data['local_affine'][windows]
        xy = _xy(j, 5) - 2 + sub
        mapped = (affine[:, :, :2] * xy[:, None]).sum(2) + affine[:, :, 2]
        return (centers + mapped) * scale

    def structure(self, sim, data):
        """M10. Confidence-weighted self-similarity adds new evidence only to the score."""
        left, right = data.pop('self_similarity')
        support = left @ right.transpose(1, 2)
        gain = 2. * self.structure_weight.tanh()
        if self.training:
            data.setdefault('guide_stats', {})['structure_gain'] = gain.detach().float()
        return sim + gain * support.to(sim.dtype)
