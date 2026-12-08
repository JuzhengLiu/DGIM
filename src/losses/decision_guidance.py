"""Training-only interventions on DGIM's geometric matches and sampled windows."""

import torch
import torch.nn.functional as F


PROTECTION_MODES = ("decision_rank_protect", "decision_rank_sham")
RANK_MODES = ("decision_rank", "decision_rank_student", *PROTECTION_MODES,
              "decision_rank_rescue", "decision_rank_grid")
DECISION_MODES = (*RANK_MODES, "decision_focal", "decision_windows")


def _tiles(b, source, height, width):
    return b * 16 + (source // width * 4 // height) * 4 + (source % width * 4 // width)


def _within_group_rank(groups, generator):
    """Random order within each group; ranks are returned in input order."""
    n = groups.numel()
    shuffled = torch.randperm(n, device=groups.device, generator=generator)
    order = shuffled[groups[shuffled].argsort(stable=True)]
    counts = groups[order].unique_consecutive(return_counts=True)[1]
    ranks = torch.empty_like(groups)
    ranks[order] = torch.arange(n, device=groups.device) - (counts.cumsum(0) - counts).repeat_interleave(counts)
    return ranks


def _balanced_pick(groups, limit, generator, priority=None):
    """Take one from each occupied region before taking a second; break ties randomly."""
    n = len(groups)
    if priority is None:
        priority = torch.zeros_like(groups)
    rank = _within_group_rank(priority * 16 + groups, generator)
    key = (priority * (n + 1) + rank) * (n + 1)
    key += torch.randperm(n, device=groups.device, generator=generator)
    return key.argsort()[:limit]


@torch.no_grad()
def set_protection_weights(data, b, i, j):
    """Measure recall of the actual inference proposals before any training subsampling."""
    n = data["conf_matrix_gt"].shape[0]
    totals = torch.bincount(data["spv_b_ids"], minlength=n)
    correct = data["conf_matrix_gt"][b, i, j].bool()
    hits = torch.bincount(b[correct], minlength=n)
    recall = hits.float() / totals.clamp_min(1)
    valid = torch.where(totals > 0)[0]
    weights = torch.ones_like(recall)
    if len(valid) > 1 and recall[valid].min() != recall[valid].max():
        # Use a separate stream so the sham doesn't change any mined negatives.
        rng = torch.Generator(device=b.device).manual_seed(data["guide_generator"].initial_seed() + 65497)
        shuffled = valid[torch.randperm(len(valid), device=b.device, generator=rng)]
        low = shuffled[recall[shuffled].argsort(stable=True)[:max(1, len(valid) // 4)]]
        if data["guide_mode"] == "decision_rank_sham":
            low = shuffled[:len(low)]
        weights[low] = data["guide_protect_factor"]
    data["rank_pair_weights"] = weights
    data["guide_stats"] = {"protected_pairs": (weights < 1).float().sum(),
                           "proposal_recall": hits.sum().float() / totals.sum().clamp_min(1)}


def _shuffle_within(values, groups, valid, generator):
    # Permute only usable scores, preserving the histogram in each image and spatial tile.
    idx = valid.nonzero(as_tuple=True)[0]
    perm = idx[torch.randperm(idx.numel(), device=idx.device, generator=generator)]
    dest = idx[groups[idx].argsort(stable=True)]
    src = perm[groups[perm].argsort(stable=True)]
    result = values.clone()
    result[dest] = values[src]
    return result


def _teacher_grid(data, view):
    f = data[f"teacher_feature{view}"].detach().flatten(2).transpose(1, 2)
    mask = data[f"teacher_mask{view}"].bool().flatten(1)
    return f, mask


def _teacher_margins(grids, b, i, j, negatives):
    (source, sm), (target, tm) = grids
    anchor = F.normalize(source[b, i].float(), dim=-1)
    positive = (anchor * F.normalize(target[b, j].float(), dim=-1)).sum(-1)
    neg_feats = F.normalize(target[b[:, None], negatives].float(), dim=-1)
    margin = positive[:, None] - (anchor[:, None] * neg_feats).sum(-1)
    valid = sm[b, i][:, None] & tm[b, j][:, None] & tm[b[:, None], negatives]
    return margin, valid


def _reference_quality(data, b, i, j, view, grids):
    truth = data["conf_matrix_gt"]
    if view:
        truth = truth.transpose(1, 2)
    height, width = data[f"teacher_mask{1-view}"].shape[-2:]
    x, y = j % width, j // width
    off = j.new_tensor([[-4,0],[4,0],[0,-4],[0,4],
                        [max(2,width//2),max(2,height//3)],[-max(2,width//3),max(2,height//2)]])
    nx, ny = x[:, None] + off[:, 0], y[:, None] + off[:, 1]
    neg = ny.clamp(0, height-1) * width + nx.clamp(0, width-1)
    margin, valid = _teacher_margins(grids, b, i, j, neg)
    valid &= (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
    # Exclude all known GT targets and their one-cell neighborhood.
    dx = j.new_tensor([-1,0,1]).repeat(3)
    dy = j.new_tensor([-1,0,1]).repeat_interleave(3)
    neighbors = ((ny[..., None]+dy).clamp(0,height-1)*width
                 + (nx[..., None]+dx).clamp(0,width-1))
    valid &= ~truth[b[:, None, None], i[:, None, None], neighbors].bool().any(-1)
    return margin.masked_fill(~valid, float("inf")).min(-1).values, valid.any(-1)


@torch.no_grad()
def prepare_positive_guidance(data, mode, weight, shuffle, generator):
    """Score fine-window candidates or focal positives in small descriptor batches."""
    b, i, j = [data[k] for k in ("spv_b_ids", "spv_i_ids", "spv_j_ids")]
    n = data["conf_matrix_gt"].shape[0]
    grids = (_teacher_grid(data, 0), _teacher_grid(data, 1))
    h, w = data["teacher_mask0"].shape[-2:]
    tiles = _tiles(b, i, h, w)
    score = torch.zeros_like(i, dtype=torch.float32)
    usable = torch.zeros_like(i, dtype=torch.bool)
    for start in range(0, len(b), 512):
        s = slice(start, start+512)
        forward, ok_f = _reference_quality(data, b[s], i[s], j[s], 0, grids)
        reverse, ok_r = _reference_quality(data, b[s], j[s], i[s], 1, grids[::-1])
        usable[s] = ok_f & ok_r
        score[s] = torch.where(usable[s], torch.minimum(forward, reverse), 0.)
    if shuffle:
        score = _shuffle_within(score, tiles, usable, generator)
    data["guide_stats"] = {"usable_fraction": usable.sum().float() / max(1, len(b))}
    if mode == "decision_focal":
        # Center over supported positives per pair. Missing teacher evidence stays at one.
        means = score.new_zeros(n).scatter_add_(0, b, score)
        counts = score.new_zeros(n).scatter_add_(0, b, usable.float())
        centered = (score - (means / counts.clamp_min(1))[b]) * usable
        maxima = score.new_zeros(n).scatter_reduce_(0, b, centered.abs(), reduce="amax")
        scale = centered / maxima[b].clamp_min(1e-6)
        data["positive_focal_weights"] = 1 + min(weight, 0.25) * scale
        data["guide_stats"]["mean_weight_change"] = scale.abs().sum() * min(weight, 0.25) / max(1,len(b))
    else:
        trusted = usable & (score > 0.02)
        # Equal mass per occupied spatial tile instead of concentrating on a few textures.
        counts = score.new_zeros(16*n).scatter_add_(0, tiles, trusted.float())
        data["window_teacher_prob"] = trusted.float() / counts[tiles].clamp_min(1)
        data["guide_stats"]["trusted_fraction"] = trusted.sum().float() / max(1,len(b))


@torch.no_grad()
def guide_windows(data, uniform_indices):
    probs = data["window_teacher_prob"]
    take = int(len(uniform_indices) * min(data["guide_weight"], 0.25))
    if take and probs.sum() > 0:
        picks = torch.multinomial(probs, take, replacement=True, generator=data["guide_generator"])
        uniform_indices[:take] = picks
    else:
        take = 0
    data["guide_stats"]["window_fraction"] = probs.new_tensor(take / max(1,len(uniform_indices)))
    return uniform_indices


@torch.no_grad()
def _mine(data, view, probabilities):
    truth = data["conf_matrix_gt"]
    src, dst = data["spv_i_ids"], data["spv_j_ids"]
    batches = data["spv_b_ids"]
    if view:
        truth, src, dst = truth.transpose(1, 2), dst, src
    h, w = data[f"hw{view}_c"]
    nh, nw = data[f"hw{1-view}_c"]
    generator = data["guide_generator"]
    with_teacher = data["guide_mode"] != "decision_rank_student"
    stratified = data["guide_mode"] == "decision_rank_grid"
    grids = (_teacher_grid(data,view), _teacher_grid(data,1-view)) if with_teacher else None
    output = []
    possible = 0
    accepted = []
    for batch_idx in range(truth.shape[0]):
        available = (batches == batch_idx).nonzero(as_tuple=True)[0]
        if not len(available):
            continue
        if stratified:
            # Forward/reverse GT union can give an anchor two legitimate target cells.
            available = available[_within_group_rank(src[available], generator) == 0]
            tiles = _tiles(torch.zeros_like(available), src[available], h, w)
            chosen = _balanced_pick(tiles, 128, generator)
        else:
            chosen = torch.randperm(len(available), device=src.device, generator=generator)[:128]
        selected = available[chosen]
        i, j = src[selected], dst[selected]
        b = batches[selected]
        forbidden = F.max_pool2d(truth[b, i].reshape(-1,1,nh,nw).float(),3,1,1).flatten(1).bool()
        if f"mask{1-view}" in data:
            forbidden |= ~data[f"mask{1-view}"][batch_idx].flatten().bool()
        scores, negatives = probabilities[b,i].masked_fill(forbidden, -1).topk(min(4, nh*nw), dim=1)
        allowed = scores >= 0
        if with_teacher:
            margin, supported = _teacher_margins(grids, b, i, j, negatives)
            allowed &= supported
            if data["guide_shuffle"]:
                groups = _tiles(b,i,h,w)[:,None].expand_as(negatives)
                margin = _shuffle_within(margin.flatten(), groups.flatten(), allowed.flatten(),
                                         generator).reshape_as(margin)
        possible += allowed.sum()
        if with_teacher:
            allowed &= margin > 0.02
        row, col = allowed.nonzero(as_tuple=True)
        accepted.append(len(row))
        # Cap real, shuffled and student-only variants at the same pair budget.
        if len(row) > 128:
            if stratified:
                tiles = _tiles(torch.zeros_like(row), i[row], h, w)
                pick = _balanced_pick(tiles, 128, generator, _within_group_rank(row, generator))
            else:
                pick = torch.randperm(len(row), device=i.device, generator=generator)[:128]
            row, col = row[pick], col[pick]
        output.append((b[row],i[row],j[row],negatives[row,col]))
    if not output:
        return (src[:0],)*4, possible, 0
    return tuple(torch.cat(xs) for xs in zip(*output)), possible, sum(accepted)


def rank_loss(data, feat0, feat1, temperature):
    """Re-evaluate sparse post-interaction log odds, avoiding extra dense gradient buffers.

    feat0/1 are the scaled coarse descriptors passed to DGIM's dot product. In a
    row or column, log(P_neg/P_gt) equals (logit_neg - logit_gt) exactly.
    """
    loss = feat0.new_zeros((),dtype=torch.float32)
    count = accepted = 0
    weighted_count = loss.new_zeros(())
    occupied = 0
    possible = loss.new_zeros(())
    for view,(source,target) in enumerate(((feat0,feat1),(feat1,feat0))):
        prob = (data["conf_matrix_0_to_1"] if view == 0
                else data["conf_matrix_1_to_0"].transpose(1,2))
        (b,i,j,neg), candidates, trusted = _mine(data, view, prob.detach())
        log_odds = (source[b,i].float() * (target[b,neg].float()-target[b,j].float())).sum(-1) / temperature
        terms = F.softplus(log_odds + 0.2)
        if "rank_pair_weights" in data:
            weights = data["rank_pair_weights"][b]
            terms = terms * weights
            weighted_count += weights.sum()
        if data["guide_mode"] == "decision_rank_grid":
            occupied += _tiles(b, i, *data[f"hw{view}_c"]).unique().numel()
        loss = loss + terms.sum()
        possible += candidates
        accepted += trusted
        count += len(b)
    stats = data.setdefault("guide_stats", {})
    stats.update(rank_constraints=loss.new_tensor(float(count)), rank_fraction=accepted / possible.clamp_min(1))
    if "rank_pair_weights" in data:
        stats["downweighted_fraction"] = (count - weighted_count) / max(1, count)
    if data["guide_mode"] == "decision_rank_grid":
        stats["occupied_tiles"] = loss.new_tensor(occupied / (2 * feat0.shape[0]))
    return loss / max(1,count)


def _interior(data, view, b, idx, border):
    h, w = data[f"hw{view}_c"]
    if f"mask{view}" in data:
        valid = data[f"mask{view}"].bool()
        height = valid.any(dim=2).sum(dim=1)[b]
        width = valid.any(dim=1).sum(dim=1)[b]
    else:
        height, width = h, w
    y, x = idx // w, idx % w
    return (y >= border) & (x >= border) & (y < height-border) & (x < width-border)


@torch.no_grad()
def _rescue_candidates(data, view, prob, threshold, border):
    b, i, j = [data[k] for k in ("spv_b_ids", "spv_i_ids", "spv_j_ids")]
    if view:
        i, j = j, i
    score = prob[b, i, j]
    top = prob.amax(2)[b, i]
    eligible = ((score >= 0.5 * threshold) & (score < threshold) & (score == top)
                & _interior(data,view,b,i,border) & _interior(data,1-view,b,j,border))
    b,i,j = b[eligible],i[eligible],j[eligible]
    grids = (_teacher_grid(data,view),_teacher_grid(data,1-view))
    usable = torch.zeros_like(b, dtype=torch.bool)
    for start in range(0,len(b),256):
        s = slice(start,start+256)
        margins, ok = _reference_quality(data,b[s],i[s],j[s],view,grids)
        usable[s] = ok & (margins > 0.02)
    b,i,j = b[usable],i[usable],j[usable]
    keep = []
    for bi in range(prob.shape[0]):
        positions = torch.where(b == bi)[0]
        tiles = _tiles(torch.zeros_like(positions), i[positions], *data[f"hw{view}_c"])
        # At most one candidate per tile, hence at most 16 per image/direction.
        keep.append(positions[_within_group_rank(tiles,data["guide_generator"]) == 0])
    keep = torch.cat(keep)
    return (b[keep],i[keep],j[keep]), len(b)


def rescue_loss(data, feat0, feat1, temperature, threshold, border):
    """Recompute only selected log-softmax rows so gradients don't retain extra dense matrices."""
    import math
    loss = feat0.new_zeros((),dtype=torch.float32)
    count = candidates = 0
    for view,(src,dst) in enumerate(((feat0,feat1),(feat1,feat0))):
        prob = data["conf_matrix_0_to_1"] if view == 0 else data["conf_matrix_1_to_0"].transpose(1,2)
        (b,i,j), eligible = _rescue_candidates(data,view,prob.detach(),threshold,border)
        candidates += eligible
        count += len(b)
        for bi in range(src.shape[0]):
            sel = b == bi
            query = src[bi,i[sel]]
            logits = (query.float() @ dst[bi].float().T) / temperature
            if f"mask{1-view}" in data:
                logits = logits.masked_fill(~data[f"mask{1-view}"][bi].bool().flatten(), -1e9)
            truth_score = logits.log_softmax(-1).gather(1,j[sel,None]).flatten()
            loss = loss + F.relu(math.log(threshold) - truth_score).sum()
    data["guide_stats"].update(rescue_candidates=loss.new_tensor(float(candidates)),
                               rescue_points=loss.new_tensor(float(count)))
    return loss / max(1,count)
