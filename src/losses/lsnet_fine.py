"""Training-only auxiliary objectives for LSNet fine matching (L2, L6–L8)."""

import torch
import torch.nn.functional as F


def _project(xy, transform):
    """Forward homography on original-image pixels, including projective validity."""
    homogeneous = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)
    q = (transform.float() @ homogeneous.unsqueeze(-1)).squeeze(-1)
    valid = q[..., 2].abs() > 1e-8
    return q[..., :2] / q[..., 2:].masked_fill(~valid[..., None], 1), valid


def _index(xy, shape, stride, nearest=False):
    """Return safe linear indices and a separate in-frame mask in resized coordinates."""
    h, w = shape
    grid = xy / stride
    x, y = (grid.round() if nearest else grid.floor()).long().unbind(-1)
    inside = (xy >= 0).all(-1) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return y.clamp(0, h - 1) * w + x.clamp(0, w - 1), inside


def _valid(data, view, b, xy):
    idx, ok = _index(xy, data[f'hw{view}_c'], 8)
    if f'mask{view}' in data:
        ok &= data[f'mask{view}'].flatten(1)[b, idx]
    return ok


def _teacher(data, view):
    feat = data[f'teacher_feature{view}'].detach()
    valid = data[f'teacher_mask{view}'].bool()
    if f'mask{view}' in data:
        valid = valid & data[f'mask{view}']
    return feat, valid


def _rows(feature, b, idx):
    return feature.flatten(2).transpose(1, 2)[b, idx].float()


def _teacher_rows(data, view, b, xy):
    feat, mask = _teacher(data, view)
    idx, inside = _index(xy, mask.shape[-2:], 8, nearest=True)
    rows = _rows(feat, b, idx)
    ok = inside & mask.flatten(1)[b, idx] & (rows.norm(dim=-1) > 1e-6)
    return F.normalize(rows, dim=-1), ok


def _pair_mean(values, weights):
    # Empty image pairs contribute exactly zero. Richly textured pairs cannot
    # dominate the batch simply by contributing more mined windows.
    return ((values * weights).sum(1) / weights.sum(1).clamp_min(1)).mean()


@torch.no_grad()
def _hard_windows(data, options, strength):
    b = data['m_bids']
    raw0, raw1 = data['mkpts0_f'].float(), data['mkpts1_f'].float()
    gt, visible = _project(raw0, data['T_0to1'][b])
    src, dst, target = raw0 / data['scale0'][b], raw1 / data['scale1'][b], gt / data['scale1'][b]
    eligible = ~data['gt_mask'][data['fine_window_ids']]
    eligible &= visible & _valid(data, 0, b, src) & _valid(data, 1, b, dst) & _valid(data, 1, b, target)
    eligible &= (gt - raw1).square().sum(-1) > options['hard_error'] ** 2

    # Score only real peaks that passed the normal fine threshold. Break ties
    # by their existing window order, without consuming any training RNG.
    pair = torch.arange(data['T_0to1'].shape[0], device=b.device)[:, None]
    keep = (pair == b) & eligible
    scores = data['fine_peak_scores'].float().expand_as(keep).masked_fill(~keep, -1)
    selected = scores.argsort(dim=1, descending=True, stable=True)[:, :options['hard_k']]
    weights = keep.gather(1, selected).float()
    stats = {'hard_peaks': weights.sum(1).mean()}
    if strength:
        a, va = _teacher_rows(data, 0, pair, src[selected])
        p, vp = _teacher_rows(data, 1, pair, target[selected])
        n, vn = _teacher_rows(data, 1, pair, dst[selected])
        gap = (a * (p - n)).sum(-1)
        margin = options['teacher_margin']
        boost = ((gap - margin) / (2 * margin)).clamp(0, 1) * (va & vp & vn)
        stats['teacher_boost_fraction'] = ((boost > 0) * weights).sum() / weights.sum().clamp_min(1)
        weights *= 1 + strength * options['teacher_boost'] * boost
    return selected, weights, stats


def _hard_loss(data, options, strength):
    selected, weights, stats = _hard_windows(data, options, strength)
    # Re-enter the differentiable branch only for selected fine confidences.
    p = data['fine_peak_scores'][selected].float().clamp(1e-6, 1 - 1e-6)
    term = -p.square() * torch.log1p(-p)
    loss = options['hard_weight'] * _pair_mean(term, weights)
    if options['mode'] == 'L6':
        base = options['hard_weight'] * _pair_mean(term.detach(), (weights > 0).float())
        stats['teacher_delta'] = loss.detach() - base
    return loss, stats


def _sample(valid, limit, seed):
    """Stratified sample without replacement, using a batch-dependent offset."""
    batch = valid.shape[0]
    flat = valid.reshape(batch, -1)
    count = flat.sum(1, keepdim=True)
    rank = torch.arange(min(limit, flat.shape[1]), device=valid.device)[None]
    k = count.clamp(1, limit)
    offset = (int(seed) * 7919) % 65537
    target = ((rank * 65537 + offset) * count) // (k * 65537)
    active = rank < count
    # Inactive slots gather index 0 or the first valid cell, with weight zero.
    target = target.masked_fill(~active, 0)
    ix = torch.searchsorted(flat.long().cumsum(1), target, right=True)
    return ix.clamp_max(flat.shape[1] - 1), active


@torch.no_grad()
def _triplet_indices(data, options):
    """Student grid anchors, true sub-window locations, and teacher-vetted negatives."""
    _, mask0 = _teacher(data, 0)
    _, mask1 = _teacher(data, 1)
    batch, h, w = mask0.shape
    b = torch.arange(batch, device=mask0.device)[:, None]
    ids = torch.arange(h * w, device=mask0.device)
    xy = torch.stack((ids % w, ids // w), -1).float()[None] * 8
    scale1 = data['scale1'][:, None]
    gt, valid = _project(xy * data['scale0'][:, None], data['T_0to1'][:, None])
    dst = gt / scale1
    t_idx, in_teacher = _index(dst, mask1.shape[-2:], 8, nearest=True)
    f_idx, in_fine = _index(dst, data['fine_map1'].shape[-2:], 2, nearest=True)
    rounded = dst.div(2).round() * 2
    valid &= mask0.flatten(1) & in_teacher & mask1.flatten(1)[b, t_idx] & in_fine
    valid &= _valid(data, 1, b, rounded) & ((gt - rounded * scale1).square().sum(-1) <= 25)
    src, active = _sample(valid, options['samples'], data.get('window_sampling_seed', 0))
    anchor_idx, _ = _index(xy[0, src], data['fine_map0'].shape[-2:], 2)
    positive_idx = f_idx[b, src]
    a, va = _teacher_rows(data, 0, b, xy[0, src])
    p, vp = _teacher_rows(data, 1, b, dst[b, src])
    active &= va & vp

    # Compare at most 128 x 128 descriptors per pair. A negative is another
    # anchor's positive location. Exclude every geometrically plausible match.
    sim = a @ p.transpose(1, 2)
    margin = sim.diagonal(dim1=1, dim2=2).unsqueeze(2) - sim
    valid_neg = active[:, :, None] & active[:, None, :] & (margin > options['teacher_margin'])
    error = gt[b, src][:, :, None] - (rounded[b, src] * scale1)[:, None]
    valid_neg &= error.square().sum(-1) > options['hard_error'] ** 2
    return b, anchor_idx, positive_idx, valid_neg


def _triplet_loss(data, options):
    b, i, j, valid_neg = _triplet_indices(data, options)
    a = F.normalize(_rows(data['fine_map0'], b, i), dim=-1)
    p = F.normalize(_rows(data['fine_map1'], b, j), dim=-1)
    sim = a @ p.transpose(1, 2)
    pos = sim.diagonal(dim1=1, dim2=2)
    neg = sim.masked_fill(~valid_neg, -2).max(2).values
    error = F.relu(options['triplet_margin'] + neg - pos)
    used = valid_neg.any(2)
    stats = {'triplets': used.float().sum(1).mean(),
             'triplet_active_fraction': ((error.detach() > 0) & used).sum() / used.sum().clamp_min(1)}
    return _pair_mean(error, used.float()), stats


def _relations(data, view, options):
    teacher, valid = _teacher(data, view)
    batch, h, w = valid.shape
    # A 4x4 mean on the /2 lattice is centred at (8x+3, 8y+3). The existing
    # cache is already registered at (8x, 8y), so sample it 3/8 of a cell
    # farther along both axes. Require all four bilinear taps at all 9 sites.
    support = F.max_pool2d((~valid).float()[:, None], 2, stride=1) == 0
    centres = F.avg_pool2d(support.float(), 3, stride=1, padding=1)[:, 0] == 1
    ids, active = _sample(centres, options['samples'], data.get('window_sampling_seed', 0))
    offsets = ids.new_tensor([[0, 0], [-1, -1], [0, -1], [1, -1], [-1, 0],
                              [1, 0], [-1, 1], [0, 1], [1, 1]])
    xy = torch.stack((ids % (w - 1), ids // (w - 1)), -1)[:, :, None] + offsets
    grid = (xy.float() + 0.875) * xy.new_tensor([2 / w, 2 / h], dtype=torch.float32) - 1
    t = F.grid_sample(teacher.float(), grid, align_corners=False).permute(0, 2, 3, 1)
    active &= (t.norm(dim=-1) > 1e-6).all(-1)
    fine = data[f'fine_map{view}']
    pooled = fine.reshape(batch, fine.shape[1], h, 4, w, 4).mean((3, 5))
    index = (xy[..., 1] * w + xy[..., 0]).clamp(0, h * w - 1)
    b = torch.arange(batch, device=ids.device)[:, None, None]
    s = _rows(pooled, b, index)

    def log_distribution(desc):
        feat = F.normalize(desc, dim=-1)
        scores = (feat[:, :, :1] * feat[:, :, 1:]).sum(-1)
        return F.log_softmax(scores / options['relation_temperature'], dim=-1)

    log_t, log_s = log_distribution(t), log_distribution(s)
    kl = (log_t.exp() * (log_t - log_s)).sum(-1).clamp_min(0)
    return _pair_mean(kl, active.float()), active.float().sum(1).mean()


def fine_auxiliary(data, options, strength):
    """Return the weighted auxiliary term and detached statistics for this batch."""
    mode = options['mode']
    if mode in ('L2', 'L6'):
        return _hard_loss(data, options, strength if mode == 'L6' else 0.)
    if strength and mode == 'L7':
        loss, stats = _triplet_loss(data, options)
        return strength * options['triplet_weight'] * loss, stats
    if strength and mode == 'L8':
        left, n0 = _relations(data, 0, options)
        right, n1 = _relations(data, 1, options)
        loss = strength * options['relation_weight'] * (left + right) * 0.5
        return loss, {'relation_centres': (n0 + n1) * 0.5}
    return data['loss'].new_zeros(()), {}
