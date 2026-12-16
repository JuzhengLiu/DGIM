"""Training-only coarse interventions for the LSNet P20 fine-tunes."""

import torch
import torch.nn.functional as F


def _within_rank(labels, order):
    """Number of previous occurrences of each label in a permutation."""
    grouped = order[labels[order].argsort(stable=True)]
    ids = labels[grouped]
    pos = torch.arange(len(ids), device=ids.device)
    starts = torch.ones_like(ids, dtype=torch.bool)
    starts[1:] = ids[1:] != ids[:-1]
    rank = pos - (pos * starts).cummax(0).values
    return rank[grouped.argsort()]


@torch.no_grad()
def stratified_windows(data, b, i, j, confidence, forward, reverse, threshold, budget, generator):
    """M07: round-robin across pairs, then strata, without replacement."""
    mutual = ((forward[b, i, j] > threshold) & (reverse[b, i, j] > threshold)
              & (forward.argmax(2)[b, i] == j) & (reverse.argmax(1)[b, j] == i))
    # Weak proposals have priority as their own stratum, regardless of direction.
    strata = torch.where(confidence < 0.5, 0, 1 + mutual.long())
    groups = b * 3 + strata
    random = torch.randperm(len(b), device=b.device, generator=generator)
    within = _within_rank(groups, random)
    across = random[within[random].argsort(stable=True)]
    pair_rank = _within_rank(b, across)
    picked = across[pair_rank[across].argsort(stable=True)[:budget]]
    n = forward.shape[0]
    pairs = torch.arange(n, device=b.device)[:, None]
    counts = (pairs == b[picked]).sum(1)
    # Conditional inclusion probability given the number drawn per stratum.
    labels = torch.arange(n * 3, device=b.device)[:, None]
    probability = (labels == groups[picked]).sum(1) / (labels == groups).sum(1).clamp_min(1)
    data['window_inclusion_probability'] = probability[groups[picked]]
    data.setdefault('guide_stats', {}).update(
        sample_fraction=confidence.new_tensor(len(picked) / max(len(b), 1)),
        min_sample_count=counts.min().float())
    return picked


@torch.no_grad()
def _competitors(data, view, budget, threshold):
    """One conflict per selected source, with up to four remote alternatives."""
    fwd = data['conf_matrix_0_to_1']
    rev = data['conf_matrix_1_to_0']
    gt = data['conf_matrix_gt']
    if view:
        fwd, rev, gt = rev.transpose(1, 2), fwd.transpose(1, 2), gt.transpose(1, 2)
    batch, count, _ = fwd.shape
    b = torch.arange(batch, device=gt.device)[:, None]
    peak, top = fwd.max(2)
    reverse_peak, reverse_top = rev.max(1)
    src = torch.arange(count, device=gt.device)[None]
    one_way = ((peak > threshold) & ((reverse_top[b, top] != src)
                                    | (reverse_peak[b, top] <= threshold)))
    wrong = gt[b, src, top] == 0
    # Prioritize wrong one-way winners, other wrong maxima, then weak true
    # peaks. Never add anchors without a geometric target to the ranking loss.
    eligible = gt.amax(2) > 0
    priority = torch.where(wrong, 1 + peak + one_way.float(), 1 - peak)
    ids = priority.masked_fill(~eligible, -1).argsort(dim=1, descending=True, stable=True)[:, :budget]
    rows = fwd[b, ids]
    targets = gt[b, ids]
    positive = rows.masked_fill(targets == 0, -1).argmax(-1, keepdim=True)
    h, w = data[f'hw{1-view}_c']
    # Mask every genuine alternative in the bidirectional GT union, and
    # offsets of up to two cells which a shifted fine window could repair.
    forbidden = F.max_pool2d(targets.reshape(-1, 1, h, w), 5, 1, 2).reshape_as(rows).bool()
    if f'mask{1-view}' in data:
        forbidden |= ~data[f'mask{1-view}'].flatten(1)[:, None].bool()
    scores, negative = rows.masked_fill(forbidden, -1).topk(min(4, h * w), dim=-1)
    valid = (scores >= 0) & eligible[b, ids, None]
    terms = torch.cat((positive, negative), -1)
    return ids, terms, valid, one_way[b, ids] & (top[b, ids] == negative[..., 0])


@torch.no_grad()
def _teacher_scores(data, view, ids, terms):
    """Sparse cosine scores of cached clean descriptors on the aligned grid."""
    b = torch.arange(ids.shape[0], device=ids.device)[:, None]
    source = data[f'teacher_feature{view}'].flatten(2).transpose(1, 2)[b, ids].float()
    target = data[f'teacher_feature{1-view}'].flatten(2).transpose(1, 2)[b[..., None], terms].float()
    valid = data[f'teacher_mask{view}'].flatten(1)[b, ids] & (source.norm(dim=-1) > 1e-6)
    support = data[f'teacher_mask{1-view}'].flatten(1)[b[..., None], terms] & (target.norm(dim=-1) > 1e-6)
    cosine = (F.normalize(source, dim=-1).unsqueeze(-2) * F.normalize(target, dim=-1)).sum(-1)
    return cosine, valid[..., None] & support


def _rank(logits, valid, margin):
    relative = logits[..., 1:] - logits[..., :1] + margin
    # log(1 + sum exp(relative)): all four alternatives compete with a
    # single GT. With no legal opponent the row and its gradient are zero.
    negatives = relative.masked_fill(~valid, -1e4)
    return torch.logsumexp(torch.cat((torch.zeros_like(logits[..., :1]), negatives), -1), -1)


def coarse_study(data, feat0, feat1, temperature, threshold):
    """M04/D15 rank one-way conflicts. D16 transfers clean cross-image distributions."""
    mode = data['fine_mode']
    settings = data['fine_settings']
    stats = data.setdefault('guide_stats', {})
    if mode in ('M12', 'D16'):
        changed = (data['changed_view'] != 0).float()
        stats['changed_view_fraction'] = changed.mean()
    teacher = mode in ('D15', 'D16') and data.get('fine_strength', 0) > 0
    if mode == 'M12' or (mode == 'D16' and not teacher):
        return
    samples = settings.get('samples', 128)
    margin = settings.get('conflict_margin', 0.5)
    b = torch.arange(len(feat0), device=feat0.device)[:, None]
    count = feat0.new_zeros(len(feat0), dtype=torch.float32)
    unilateral = base = extra = trusted = count
    for view, (source, target) in enumerate(((feat0, feat1), (feat1, feat0))):
        ids, terms, valid, single = _competitors(data, view, (samples + 1 - view) // 2, threshold)
        active = valid.any(-1)
        count = count + active.sum(1)
        unilateral = unilateral + (single & active).sum(1)
        # Recompute only the selected student logits for autograd. No extra
        # dense confidence matrix or dense teacher correlations are retained.
        logits = (source[b, ids].float().unsqueeze(2)
                  * target[b[..., None], terms].float()).sum(-1) / temperature
        if mode != 'D16':
            base = base + _rank(logits, valid, margin).sum(1)
        if not teacher:
            continue
        cosine, support = _teacher_scores(data, view, ids, terms)
        allowed = valid & support[..., :1] & support[..., 1:]
        gap = cosine[..., :1] - cosine[..., 1:]
        if mode == 'D15':
            # The parent's candidates, geometry and base loss are unchanged.
            # Only confidently resolved contests add a teacher margin term.
            reliable = allowed & (gap > settings.get('teacher_margin', 0.05))
            keep = reliable.any(-1)
            extra = extra + _rank(logits, reliable, margin + gap.clamp(0, 1)).sum(1)
        else:
            # D16: the clean teacher must agree with the geometric winner.
            # Compare distributions on exactly the same candidate support.
            keep = allowed.any(-1) & ((gap > 0) | ~allowed).all(-1)
            exclude = torch.cat((torch.zeros_like(keep[..., None]), ~allowed), -1)
            log_t = F.log_softmax((cosine / settings.get('cross_temperature', 0.07))
                                  .masked_fill(exclude, -1e4), -1)
            log_s = F.log_softmax(logits.masked_fill(exclude, -1e4), -1)
            kl = (log_t.exp() * (log_t - log_s)).sum(-1).clamp_min(0)
            extra = extra + (kl * keep).sum(1)
        trusted = trusted + keep.sum(1)
    stats['conflicts'] = count.mean()
    stats['unilateral_fraction'] = unilateral.sum() / count.sum().clamp_min(1)
    if mode != 'D16':
        data['study_aux'] = settings.get('conflict_weight', 0.03) * (base / count.clamp_min(1)).mean()
    if teacher:
        stats['teacher_support'] = trusted.sum() / count.sum().clamp_min(1)
        distilled = extra / trusted.clamp_min(1)
        if mode == 'D16':
            # Increase attention to the changed 20% while retaining the same
            # expected loss scale over the entire augmentation distribution.
            distilled = distilled * (1 + changed) / 1.2
        data['study_teacher'] = distilled.mean()
