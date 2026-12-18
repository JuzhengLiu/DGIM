"""Candidate-level geometry for the P20 fine-tunes.

Student inputs are predicted correspondences only. Ground truth and the clean
DINO cache are used exclusively to construct training targets.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

from src.losses.lsnet_fine import _project, _teacher, _valid
from src.config.fine_study import LOCAL_GEOMETRY, V33_STUDIES


def _xy(index, width):
    return torch.stack((index % width, index // width), -1).float()


def _scale(data, view, pair):
    return data[f'scale{view}'][pair].float() if f'scale{view}' in data else pair.new_ones((len(pair), 2)).float()


def _mlp(channels):
    head = nn.Sequential(nn.Linear(channels, 32), nn.ReLU(), nn.Linear(32, 16),
                         nn.ReLU(), nn.Linear(16, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def _predict(head, features):
    return head(features.to(head[0].weight.dtype)).squeeze(-1).float()


def _balanced(logits, positive, valid, pair, batch):
    # Equal class weights within a pair, then equal weight for each represented pair.
    loss = F.binary_cross_entropy_with_logits(logits, positive.float(), reduction='none')
    present = torch.arange(batch, device=pair.device)[:, None] == pair
    weights = torch.stack((present & valid & positive, present & valid & ~positive)).float()
    counts = weights.sum(-1)
    by_class = (weights * loss).sum(-1) / counts.clamp_min(1)
    by_pair = by_class.sum(0) / (counts > 0).sum(0).clamp_min(1)
    return by_pair.sum() / (counts.sum(0) > 0).sum().clamp_min(1)


@torch.no_grad()
def _window_targets(data, pair, u, v):
    """A valid discrete match proves feasibility. Reject only separated boxes.

    The boxes include the two offset regressors' full +/-1 resized pixel
    travel. The projection of a rectangle lies inside the bounding box of its
    four projected corners if the projective horizon does not cross it.
    """
    s0, s1 = _scale(data, 0, pair)[:, None], _scale(data, 1, pair)[:, None]
    h = data['T_0to1'][pair, None].float()
    x = _xy(u, data['hw0_c'][1])[:, None] * 8
    y = _xy(v, data['hw1_c'][1])[:, None] * 8
    grid = x + 2 * (_xy(torch.arange(25, device=u.device), 5) - 2)
    proj, visible = _project(grid * s0, h)
    nearest = y + 2 * ((proj / s1 - y) / 2).round().clamp(-2, 2)
    valid = visible & _valid(data, 0, pair[:, None], grid) & _valid(data, 1, pair[:, None], nearest)
    feasible = (valid & ((proj - nearest * s1).square().sum(-1) <= 25)).any(1)

    corners = (x + x.new_tensor([[-5, -5], [5, -5], [-5, 5], [5, 5]])) * s0
    warped, finite = _project(corners, h)
    z = (corners * h[:, :, 2, :2]).sum(-1) + h[:, :, 2, 2]
    stable = finite.all(1) & ((z > 0).all(1) | (z < 0).all(1))
    gap = torch.maximum(warped.amin(1) - ((y + 5) * s1)[:, 0],
                        ((y - 5) * s1)[:, 0] - warped.amax(1))
    impossible = stable & (gap.clamp_min(0).square().sum(1) > 25)
    return feasible, feasible | impossible


@torch.no_grad()
def _teacher_evidence(data, pair, u, v, *, percentiles=False):
    """Compare paired cells against a sparse bank of spatially distinct regions."""
    banks = []
    for view in (0, 1):
        f, mask = _teacher(data, view)
        h, w = f.shape[-2:]
        feat = F.normalize(f.flatten(2).transpose(1, 2).float(), dim=-1)
        valid = mask.flatten(1) & (feat.square().sum(-1) > .5)
        stride = max(1, min(h, w) // 8)
        ids = torch.arange(h*w, device=f.device).reshape(h, w)[stride//2::stride, stride//2::stride].flatten()
        banks.append((feat, valid, ids, w))

    def competitor(left, right, src, dst):
        q, _, _, _ = left
        k, valid, ids, width = right
        sim = (q @ k[:, ids].transpose(1, 2))[pair, src]
        gap = _xy(ids, width) - _xy(dst, width)[:, None]
        other = valid[pair[:, None], ids] & (gap.square().sum(-1) >= 4)
        if percentiles:
            # A weak peak may still be distinctive in both images. Compare
            # only to valid, spatially separate cells, counting ties against it.
            count = other.sum(-1)
            wins = (other & (sim < score[:, None])).sum(-1)
            return (wins / count.clamp_min(1)).masked_fill(count < 8, -2.)
        return sim.masked_fill(~other, -2).amax(-1)

    left, right = banks
    score = (left[0][pair, u] * right[0][pair, v]).sum(-1)
    fwd = competitor(left, right, u, v)
    rev = competitor(right, left, v, u)
    valid = left[1][pair, u] & right[1][pair, v] & (fwd > -2) & (rev > -2)
    if percentiles:
        return fwd, rev, valid
    return score - fwd, score - rev, valid


@torch.no_grad()
def _neighbors(data, pair, u, v, count):
    """Spatial lookup in the complete mutual coarse predictions before sampling."""
    g, a, b, _ = data['full_coarse_ids']
    pf, pr = data['conf_matrix_0_to_1'], data['conf_matrix_1_to_0']
    mutual = (pf.argmax(2)[g, a] == b) & (pr.argmax(1)[g, b] == a)
    g, a, b = g[mutual], a[mutual], b[mutual]
    fwd, rev = pf[g, a, b].float(), pr[g, a, b].float()
    quality = torch.sqrt(fwd * rev)
    # One sentinel row makes even an empty support set safe to gather.
    lookup = g.new_zeros(pf.shape[:2])
    lookup[g, a] = torch.arange(1, len(a)+1, device=g.device)
    h, w = data['hw0_c']
    offsets = (_xy(torch.arange(81, device=g.device), 9) - 4).long()
    cells = _xy(u, w)[:, None].long() + offsets
    x, y = cells.unbind(-1)
    ids = (x + w*y).clamp(0, h*w-1)
    idx = lookup[pair[:, None], ids]
    good = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (idx > 0)
    good &= (ids != u[:, None]) & (F.pad(b, (1, 0))[idx] != v[:, None])
    priority = F.pad(quality, (1, 0))[idx] / (1 + .1*offsets.square().sum(-1))
    best = priority.masked_fill(~good, -1).argsort(dim=1, descending=True, stable=True)[:, :count]
    support = idx.masked_fill(~good, 0).gather(1, best)
    return (g, a, b), torch.stack((fwd, rev, quality), -1), support


def _affine_offset(x, y, weight):
    """Weighted local affine prediction at x=0, using a centered 2x2 covariance."""
    mx, my = (v.mul(weight[..., None]).sum(1) for v in (x, y))
    a, b = (x - mx[:, None]).unbind(-1)
    xx = (weight*a*a).sum(-1)
    xy = (weight*a*b).sum(-1)
    yy = (weight*b*b).sum(-1)
    det = xx*yy - xy.square()
    span = (xx + yy).square()
    stable = det > .015 * span.clamp_min(1e-6)
    dx, dy = mx.unbind(-1)
    # Intercept in target coordinates relative to the observed target point.
    cx = (yy*dx - xy*dy) / det.clamp_min(1e-4)
    cy = (xx*dy - xy*dx) / det.clamp_min(1e-4)
    factor = weight * (a*cx[:, None] + b*cy[:, None])
    correction = (factor[..., None] * (y - my[:, None])).sum(1)
    return my - correction, stable


def _affine_error(x, y, weight):
    offset, stable = _affine_offset(x, y, weight)
    return offset.norm(dim=-1).clamp_max(16), stable


def _fit_log_prob(logits, quality, trusted):
    """Restrict the actual affine weights to the teacher's trusted support."""
    log_mass = quality.detach().float().clamp_min(1e-30).log() + F.logsigmoid(logits.float())
    return F.log_softmax(log_mass.masked_fill(~trusted, -1e4), dim=1)


def _redistribute(weight, trusted, q):
    mass = (weight * trusted).sum(1, keepdim=True)
    return torch.where(trusted, mass * q, weight)


@torch.no_grad()
def _verify_teacher(data, pair, x, y, dx, dy, weight, trusted, q, eligible):
    """Validate a proposed fit against true projections of BOTH fine endpoints.

    x, y are resized pixels. Each fitted intercept is in coarse cells relative
    to the other endpoint, which may itself be an incorrect correspondence.
    """
    proposed = _redistribute(weight, trusted, q)
    s0, s1 = _scale(data, 0, pair), _scale(data, 1, pair)
    truth1, vis1 = _project(x * s0, data['T_0to1'][pair])
    truth0, vis0 = _project(y * s1, data['T_1to0'][pair])

    def error(w):
        forward, ok1 = _affine_offset(dx, dy, w)
        reverse, ok0 = _affine_offset(dy, dx, w)
        e1 = ((y + 8 * forward) * s1 - truth1).norm(dim=1)
        e0 = ((x + 8 * reverse) * s0 - truth0).norm(dim=1)
        return .5 * (e1 + e0), ok0 & ok1

    student, stable0 = error(weight)
    teacher, stable1 = error(proposed)
    usable = eligible & vis0 & vis1 & stable0 & stable1
    accepted = usable & (teacher < student)
    count = usable.sum().clamp_min(1)
    stats = dict(geo_acceptance=accepted.sum() / count,
                 geo_student_px=student.masked_fill(~usable, 0.).sum() / count,
                 geo_proposal_px=teacher.masked_fill(~usable, 0.).sum() / count,
                 geo_gain_px=(student - teacher).masked_fill(~accepted, 0.).sum()
                 / accepted.sum().clamp_min(1))
    return accepted, stats


@torch.no_grad()
def _conflicts(x, y, pair, p, eligible):
    """M05: sparse soft competition, with one unassigned option per endpoint."""
    # Use exact fine-grid positions, including both image and pair IDs.
    edge = torch.cat((pair[:, None], x, y), 1)
    # Stable ordering: strongest candidate first in each endpoint's list.
    rank = p.masked_fill(~eligible, -1).argsort(descending=True, stable=True)

    def near(end, other):
        key = pair * (1 << 32) + end[:, 0] * (1 << 16) + end[:, 1]
        order = rank[key[rank].argsort(stable=True)]
        left = torch.searchsorted(key[order], key)
        at = left[:, None] + torch.arange(9, device=p.device)
        ix = order[at.clamp_max(len(p) - 1)]
        candidate = (at < len(p)) & (key[ix] == key[:, None]) & eligible[ix]
        # A repeated sample of the very same edge cannot be its own competitor.
        candidate &= (edge[ix] != edge[:, None]).any(-1)
        # The v30 sampler draws with replacement. Count each competing edge
        # once even when a different window shares its exact two endpoints.
        partner = other[ix]
        prior = torch.arange(9, device=p.device)
        duplicate = ((partner[:, :, None] == partner[:, None, :]).all(-1)
                     & candidate[:, None, :] & (prior[:, None] > prior))
        candidate &= ~duplicate.any(-1)
        separation = (other[ix] - other[:, None]).float().square().sum(-1)
        return ix, candidate * (separation / 4).clamp_max(1)

    row, col = near(x, y), near(y, x)

    def mass(z, rivals):
        index, strength = rivals
        return (z[index] * strength).sum(-1)

    # Soft capacity allows multiple nearby matches under magnification.
    q = p
    for _ in range(2):
        q = q / (.1 + q + mass(q, row))
        q = q / (.1 + q + mass(q, col))
    r, c = mass(p, row), mass(p, col)
    return torch.stack((q, r, c, q-p), 1), (r+c > 0)


class FineGeometry(nn.Module):
    def __init__(self, study):
        super().__init__()
        self.mode = study['mode']
        self.weight = study.get('geo_weight', .05)
        self.distill = study.get('geo_distill_weight', .02)
        self.count = study.get('geo_neighbors', 10)
        self.local = self.mode in LOCAL_GEOMETRY
        self.negative_limit = study.get('geo_negative_limit', 2.4)
        self.threshold = study.get('threshold', .1)
        self.window = self.mode in ('M02', 'D14')
        # Only the geometry modes add a reliability head for support points.
        with torch.random.fork_rng(devices=[]):
            self.head = _mlp(6 + (6 if self.window else 4))
            if self.local:
                self.neighbor = _mlp(4)
            if self.mode in ('N04', 'N05', 'N08'):
                from .d13_rescue import D13Rescue
                self.rescue = D13Rescue(self.mode, self.threshold)

    def _local(self, data, pair, u, v, x, y, real):
        if self.mode in ('N01', 'N02', 'N03', *V33_STUDIES):
            from .d13_support import make_support, refine_support
            (g, a, b), cues, idx = make_support(self.mode, data, pair, u, v, self.count)
        else:
            (g, a, b), cues, idx = _neighbors(data, pair, u, v, self.count)
        point0 = _xy(a, data['hw0_c'][1]) * 8
        point1 = _xy(b, data['hw1_c'][1]) * 8
        dx = (F.pad(point0, (0, 0, 1, 0))[idx] - x[:, None]) / 8
        dy = (F.pad(point1, (0, 0, 1, 0))[idx] - y[:, None]) / 8
        support = idx != 0
        spread = (dx-dy).norm(dim=2).clamp_max(8)
        evidence = torch.cat((F.pad(cues, (0, 0, 1, 0))[idx], spread[..., None]), 2)
        logits = _predict(self.neighbor, evidence)
        weight = support * evidence[:, :, 2] * logits.sigmoid()
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-6)
        if self.mode == 'N01':
            weight = refine_support(self.mode, dx, dy, weight, support)
        fwd, sx = _affine_error(dx, dy, weight)
        rev, sy = _affine_error(dy, dx, weight)
        count = support.sum(1)
        active = sx & sy & (count >= 4)
        if self.mode == 'S02':
            # Isolate the reverse residual feature, keeping eligibility fixed.
            rev = torch.zeros_like(rev)
        elif self.mode == 'W01':
            # Remove both affine residual inputs. Support, stability checks
            # and the other two geometric inputs stay identical to D13.
            fwd, rev = torch.zeros_like(fwd), torch.zeros_like(rev)
        feats = torch.stack((fwd, rev, count.float()/self.count, (spread * weight).sum(1)), 1)
        if self.training:
            gt, visible = _project(point0 * _scale(data, 0, g), data['T_0to1'][g])
            truth = visible & ((gt/_scale(data, 1, g) - point1).square().sum(1) <= 64)
            good = F.pad(truth, (1, 0))[idx]
            use = support & (active & real)[:, None]
            neighbor_loss = F.binary_cross_entropy_with_logits(logits, good.float(), reduction='none')
            data['study_aux'] = self.weight * .5 * (neighbor_loss * use).sum() / use.sum().clamp_min(1)
            if self.mode == 'S01':
                data['study_aux'] = data['study_aux'] * 0.
            if self.mode != 'M01' and data.get('fine_strength', 0):
                # Teach a distribution on reliable inlier neighbors. Ground
                # truth and the teacher never change the support used above.
                left, right, valid = _teacher_evidence(data, g, a, b)
                gap = torch.minimum(left, right)
                trusted = use & good & F.pad(valid & (gap > 0), (1, 0))[idx]
                target = F.pad(gap, (1, 0))[idx] / .08
                target = target - spread * .25
                reliable = trusted.sum(1) >= 2
                q = F.softmax(target.masked_fill(~trusted, -1e4), 1)
                if self.mode in ('T2', 'T3'):
                    stats = data['guide_stats']
                    stats['geo_eligible_fraction'] = reliable.sum() / real.sum().clamp_min(1)
                    if self.mode == 'T3':
                        reliable, verification = _verify_teacher(
                            data, pair, x, y, dx, dy, weight, trusted, q, reliable)
                        stats.update(verification)
                    log_p = _fit_log_prob(logits, evidence[:, :, 2], trusted)
                    # L2 norm of each unscaled KL gradient w.r.t. neighbor logits.
                    with torch.no_grad():
                        grad = (log_p.exp() - q) * torch.sigmoid(-logits) * trusted
                        stats['geo_kl_grad'] = (grad.norm(dim=1) * reliable).sum() / reliable.sum().clamp_min(1)
                else:
                    log_p = F.log_softmax(logits.masked_fill(~use, -1e4), 1)
                kl = (q * (q.clamp_min(1e-12).log() - log_p)).sum(1).clamp_min(0)
                data['study_teacher'] = self.distill * (kl * reliable).sum() / reliable.sum().clamp_min(1)
                data['guide_stats']['geo_teacher_fraction'] = reliable.sum() / real.sum().clamp_min(1)
        return feats, active

    def _teach_window(self, data, pair, u, v, logits, valid, good):
        left, right, ok = _teacher_evidence(data, pair, u, v)
        # Both directions must agree with geometry. A single low similarity
        # cannot supply a negative target.
        reliable = ok & valid & torch.where(good, torch.minimum(left, right) > .01,
                                           torch.maximum(left, right) < -.01)
        target = ((left + right) / .12).sigmoid()
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        data['study_teacher'] = self.distill * (loss * reliable).sum() / reliable.sum().clamp_min(1)
        data['guide_stats']['geo_teacher_fraction'] = reliable.sum() / valid.sum().clamp_min(1)

    def forward(self, conf, b, i, j, prob, src, dst, data):
        pair, u, v = (data[k][b] for k in ('b_ids', 'i_ids', 'j_ids'))
        real = ~data['gt_mask'][b] if self.training else torch.ones_like(b, dtype=torch.bool)
        if self.training:
            stats = data.setdefault('guide_stats', {})
        x = src.detach().float() / _scale(data, 0, pair)
        y = dst.detach().float() / _scale(data, 1, pair)
        fwd, rev = (data[k][pair, u, v].detach().float()
                    for k in ('conf_matrix_0_to_1', 'conf_matrix_1_to_0'))
        c = conf[b].float()
        peak = conf[b, i, j].float()
        runner = c.flatten(1).topk(2, dim=1).values[:, 1]
        norm = c / c.sum((1, 2), keepdim=True).clamp_min(1e-8)
        entropy = -(norm * norm.clamp_min(1e-10).log()).sum((1, 2)) / math.log(c.shape[-1]**2)
        common = torch.stack((peak, runner, peak-runner, entropy, fwd, rev), 1)
        if self.mode == 'W02':
            # Only hide fine-window cues from the gate. The peak still
            # defines the original candidate probability and fine loss.
            common = torch.cat((torch.zeros_like(common[:, :4]), common[:, 4:]), 1)
        if self.local:
            extra, active = self._local(data, pair, u, v, x, y, real)
        elif self.window:
            left, right = (f[b].float().mean(1) for f in data['study_windows'])
            extra = torch.stack((c.amax(1).mean(1), c.amax(2).mean(1),
                                 c.sum((1, 2))/c.shape[-1],
                                 left.norm(dim=1).log1p(), right.norm(dim=1).log1p(),
                                 F.cosine_similarity(left, right, dim=1)), 1)
            active = torch.ones_like(real)
        else:
            extra, active = _conflicts((x/2).round().long(), (y/2).round().long(),
                                       pair, prob.float(), real)
        logits = _predict(self.head, torch.cat((common, extra), 1))
        # The neutral head is an exact identity even for p==1. Only discrete
        # selection consumes the detached result. The losses train the head.
        delta = (logits * .5).tanh()
        delta = torch.where(delta < 0, self.negative_limit * delta, .8 * delta)
        if self.mode in ('N04', 'N05', 'N08'):
            delta = self.rescue(delta, logits, common, conf, b, i, j, pair, u, v,
                                real, active, src, dst, data)
        multiplier = delta.detach().masked_fill(~(real & active), 0.).exp()
        p = prob.float()
        adjusted = p * multiplier / (1 + p * (multiplier - 1))
        if self.training:
            if self.window:
                good, defined = _window_targets(data, pair, u, v)
            else:
                gt, defined = _project(src.detach().float(), data['T_0to1'][pair])
                good = (gt - dst.detach().float()).square().sum(-1) <= 25.
            valid = real & active & defined
            loss = _balanced(logits, good, valid, pair, data['T_0to1'].shape[0])
            data['study_aux'] = data.get('study_aux', 0.) + self.weight * loss
            if self.mode in ('N06', 'N07', 'T4'):
                from src.losses.d13_decision import decision_loss
                extra_loss, measures = decision_loss(self.mode, p, delta, valid, good, pair,
                                                     data['T_0to1'].shape[0], self.threshold)
                data['study_aux'] = data['study_aux'] + extra_loss
                stats.update(measures)
            if self.mode == 'D14' and data.get('fine_strength', 0):
                self._teach_window(data, pair, u, v, logits, valid, good)
            denom = real.sum().clamp_min(1)
            stats.update(geo_pos=(valid & good).sum().float(),
                         geo_neg=(valid & ~good).sum().float(),
                         geo_active=(active & real).sum() / denom,
                         geo_changed=(real & ((p > .1) != (adjusted > .1))).sum() / denom)
        return adjusted
