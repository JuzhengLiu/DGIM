"""Sparse support selection and one-step robust local fitting for D13."""

import torch
import torch.nn.functional as F

from src.config.fine_study import V33_STUDIES
from .fine_geometry import _neighbors, _xy


def _lookup(hw, size, batch, src, dst, pair, u, v, radius):
    """Return 1-based support ids in a fixed lattice, zero for missing cells."""
    h, w = hw
    table = src.new_zeros((size, h * w))
    table[batch, src] = torch.arange(1, len(src) + 1, device=src.device)
    side = 2 * radius + 1
    offsets = (_xy(torch.arange(side * side, device=src.device), side) - radius).long()
    x = (u % w)[:, None] + offsets[:, 0]
    y = (u // w)[:, None] + offsets[:, 1]
    cells = (x + y * w).clamp(0, h * w - 1)
    ids = table[pair[:, None], cells]
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    valid &= (cells != u[:, None]) & (F.pad(dst, (1, 0))[ids] != v[:, None])
    return ids.masked_fill(~valid, 0), offsets


def _adaptive_box(ids, delta, count):
    """Smallest 5/9/13-cell square containing enough independent predictions."""
    ring = delta.abs().amax(1)
    enough2 = ((ids > 0) & (ring <= 2)).sum(1, keepdim=True) >= count
    enough4 = ((ids > 0) & (ring <= 4)).sum(1, keepdim=True) >= count
    radius = torch.where(enough2, 2, torch.where(enough4, 4, 6))
    return ids.masked_fill(ring > radius, 0), radius


def _opposite_near(ids, points, center, w, radius):
    other = F.pad(points, (1, 0))[ids]
    dx = other % w - (center % w)[:, None]
    dy = other // w - (center // w)[:, None]
    return (dx.abs() <= radius) & (dy.abs() <= radius)


@torch.no_grad()
def make_support(mode, data, pair, u, v, count):
    """Use only mutual predictions before DGIM sampling and GT padding."""
    if mode not in ('N02', 'N03', *V33_STUDIES):
        return _neighbors(data, pair, u, v, count)
    g, a, b, _ = data['full_coarse_ids']
    pf, pr = data['conf_matrix_0_to_1'], data['conf_matrix_1_to_0']
    mutual = (pf.argmax(2)[g, a] == b) & (pr.argmax(1)[g, b] == a)
    g, a, b = g[mutual], a[mutual], b[mutual]
    fwd, rev = pf[g, a, b].float(), pr[g, a, b].float()
    quality = (fwd * rev).sqrt()
    padded = F.pad(quality, (1, 0))
    h0, h1 = data['hw0_c'], data['hw1_c']
    limit = 4 if mode == 'N02' else 6
    ids, delta = _lookup(h0, len(pf), g, a, b, pair, u, v, limit)
    distance = 1 + .1 * delta.square().sum(-1)
    radius0 = radius1 = limit
    if mode != 'N02':
        ids, radius0 = _adaptive_box(ids, delta, count)
    if mode in ('N02', 'T1'):
        other, _ = _lookup(h1, len(pf), g, b, a, pair, v, u, limit)
        if mode == 'T1':
            # The same patch can be dense in only one view. Select each
            # radius independently before computing the intersection.
            other, radius1 = _adaptive_box(other, delta, count)
        # Every mutual edge near both endpoints occurs in both lists. Keep it
        # once on the source side, above all one-sided candidates (p <= 1).
        both = _opposite_near(ids, b, v, h1[1], radius1)
        other = other.masked_fill(_opposite_near(other, a, u, h0[1], radius0), 0)
        priority = torch.cat((padded[ids] / distance + both, padded[other] / distance), 1)
        ids = torch.cat((ids, other), 1)
    else:
        priority = padded[ids] / distance
    order = priority.masked_fill(ids == 0, -1).argsort(dim=1, descending=True, stable=True)
    return (g, a, b), torch.stack((fwd, rev, quality), 1), ids.gather(1, order[:, :count])


def _residual(x, y, weight):
    """Squared residual of each support under the weighted affine fit."""
    xc, yc = (z - (weight[..., None] * z).sum(1, keepdim=True) for z in (x, y))
    a, b = xc.unbind(-1)
    aa = (weight * a.square()).sum(1)
    ab = (weight * a * b).sum(1)
    bb = (weight * b.square()).sum(1)
    det = aa * bb - ab.square()
    stable = det > .015 * (aa + bb).square().clamp_min(1e-6)
    inv = torch.where(stable, det.clamp_min(1e-4).reciprocal(), 0.)[:, None]
    ax = (weight[..., None] * a[..., None] * yc).sum(1)
    bx = (weight[..., None] * b[..., None] * yc).sum(1)
    slope0 = (bb[:, None] * ax - ab[:, None] * bx) * inv
    slope1 = (aa[:, None] * bx - ab[:, None] * ax) * inv
    diff = yc - a[..., None] * slope0[:, None] - b[..., None] * slope1[:, None]
    return diff.square().sum(-1), stable


def refine_support(mode, dx, dy, weight, support):
    """N01. One differentiable Cauchy IRLS update, scale one coarse cell."""
    if mode != 'N01':
        return weight
    w = weight.float()
    fwd, ok0 = _residual(dx.float(), dy.float(), w)
    rev, ok1 = _residual(dy.float(), dx.float(), w)
    refined = (w * support) / (1 + .5 * (fwd + rev))
    total = refined.sum(1, keepdim=True)
    active = ok0 & ok1 & (support.sum(1) >= 4) & (total[:, 0] > 1e-6)
    return torch.where(active[:, None], refined / total.clamp_min(1e-6), w)
