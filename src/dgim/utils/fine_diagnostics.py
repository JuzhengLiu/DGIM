"""Post-hoc P20 diagnostics for one evaluation image pair, before the 4096 cap."""

import torch


FINE_COUNTS = ('kept_true', 'kept_false', 'removed_true', 'removed_false',
               'promoted_true', 'promoted_false', 'empty_windows', 'empty_passed', 'solvable_wrong',
               'offset_fixed', 'offset_broken', 'top3_recoverable', 'top3_fixed', 'top3_broken')


def _project(points, transform):
    points = points.double()
    p = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1) @ transform.T
    valid = torch.isfinite(p).all(-1) & (p[..., 2].abs() > 1e-10)
    return p[..., :2] / p[..., 2:].masked_fill(~valid[..., None], 1.), valid


def _grid(batch, side):
    coarse = batch['i_ids' if side == 0 else 'j_ids']
    pairs = batch['b_ids']
    device = coarse.device
    h, w = batch[f'hw{side}_c']
    stride = batch['hw0_f'][0] // batch['hw0_c'][0]
    if side == 1 and 'warped_grid1' in batch:
        xy = batch['warped_grid1']
    else:
        index = torch.arange(25, device=device)
        delta = torch.stack((index % 5, index // 5), 1) - 2
        center = torch.stack((coarse % w, coarse // w), 1) * stride
        xy = center[:, None] + delta
    x, y = xy.unbind(-1)
    valid = (x >= 0) & (x <= w * stride - 1) & (y >= 0) & (y <= h * stride - 1)
    if f'mask{side}' in batch:
        xx = (x.long() // stride).clamp(0, w - 1)
        yy = (y.long() // stride).clamp(0, h - 1)
        valid &= batch[f'mask{side}'][pairs[:, None], yy, xx]
    pixels = xy.double() * (batch['hw0_i'][0] / batch['hw0_f'][0])
    if f'scale{side}' in batch:
        pixels *= batch[f'scale{side}'][pairs, None]
    return pixels, valid


def _valid_peaks(batch, h):
    # Check every point pair on the actual sampled lattice. An empty window
    # means no discrete candidate at <=5 px, not a proof no offset could help.
    src, vs = _grid(batch, 0)
    dst, vd = _grid(batch, 1)
    warped, finite = _project(src, h)
    dist = (warped[..., 0, None] - dst[:, None, :, 0]).square()
    dist.add_((warped[..., 1, None] - dst[:, None, :, 1]).square())
    return (dist <= 25.) & (vs & finite)[..., None] & vd[:, None, :]


@torch.no_grad()
def fine_diagnostics(batch, transform):
    """Use the evaluator's original pixel homography *after* matching.

    Kept, removed, promoted refer to before vs after threshold decisions for
    the same peak. Correctness for these three uses the final subpixel points.
    The M03 counters separately measure position switches on the discrete grid.
    """
    if 'fine_trace' not in batch:
        return {}
    trace = batch['fine_trace']
    if not trace:
        return dict.fromkeys(FINE_COUNTS, 0)
    win, i, j = (trace[k] for k in ('win', 'i', 'j'))
    h = torch.as_tensor(transform, device=win.device, dtype=torch.float64)
    valid = _valid_peaks(batch, h)
    empty = ~valid.flatten(1).any(1)
    discrete = valid[win, i, j]
    predicted, finite = _project(trace['src'], h)
    correct = finite & ((predicted - trace['dst']).square().sum(1) <= 25.)
    conf = batch['conf_matrix_fine']
    raw = conf[win, i, j] > trace['threshold']
    kept = trace['kept']
    stats = {}
    for name, mask in (('kept', raw & kept), ('removed', raw & ~kept), ('promoted', ~raw & kept)):
        stats[name + '_true'] = (mask & correct).sum()
        stats[name + '_false'] = (mask & ~correct).sum()
    # Count windows just once if half precision produces tied peaks.
    admitted = torch.zeros_like(empty)
    admitted[win[kept]] = True
    solved = torch.zeros_like(empty)
    solved[win[kept & discrete]] = True
    stats.update(empty_windows=empty.sum(), empty_passed=(empty & admitted).sum(),
                 solvable_wrong=(~empty & admitted & ~solved).sum(),
                 offset_fixed=(kept & ~discrete & correct).sum(),
                 offset_broken=(kept & discrete & ~correct).sum())
    if 'near' in trace:
        # Replay the same distinct 4D proposals as M03 without running its MLP.
        scores = conf[win].flatten(1)
        top = scores.argmax(1)
        first = valid[win, top // 25, top % 25]
        alt = torch.zeros_like(first)
        for _ in range(2):
            scores = scores.masked_fill(trace['near'][top], -1.)
            prob, top = scores.max(1)
            alt |= (prob.float() > trace['threshold']) & valid[win, top // 25, top % 25]
        stats.update(top3_recoverable=(~first & alt).sum(), top3_fixed=(~first & discrete).sum(),
                     top3_broken=(first & ~discrete).sum())
    result = dict.fromkeys(FINE_COUNTS, 0)
    result.update(zip(stats, torch.stack(list(stats.values())).tolist()))
    return result
