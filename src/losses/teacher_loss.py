"""Feature-only distillation; training never loads the frozen teacher."""

import torch
import torch.nn.functional as F


TEACHER_MODES = ("pointwise_cosine", "spatial_energy", "local_affinity",
                 "cross_view_margin", "cross_view_distribution")


def teacher_weight(epoch, *, enabled, weight, ramp_epochs, stop_epoch, start_epoch=0):
    """Ramp over epochs 0..4, decay over 5..9, and disable at epoch 10.

    With the default epoch counts the multipliers are .2, .4, .6, .8, 1,
    1, .8, .6, .4, .2, followed by zero.
    """
    if not enabled or epoch < start_epoch or epoch >= stop_epoch:
        return 0.0
    epoch, stop_epoch = epoch - start_epoch, stop_epoch - start_epoch
    if weight < 0 or start_epoch < 0 or not 0 < ramp_epochs < stop_epoch:
        raise ValueError("Teacher scheduling requires a nonnegative start and 0 < ramp_epochs < active epochs.")
    if epoch < ramp_epochs:
        multiplier = (epoch + 1) / ramp_epochs
    else:
        multiplier = (stop_epoch - epoch) / (stop_epoch - ramp_epochs)
    return float(weight) * multiplier


def masked_cosine_feature_loss(student, teacher, valid_mask, eps=1e-6):
    """Channel-normalized cosine distance on the aligned valid BCHW grid."""
    if student.ndim != 4 or teacher.shape != student.shape:
        raise ValueError(
            "Student projection and cached teacher must have identical BCHW shapes; "
            f"got {tuple(student.shape)} and {tuple(teacher.shape)}."
        )
    if valid_mask.shape != (student.shape[0], *student.shape[-2:]):
        raise ValueError("The cached teacher mask must have shape [B, H, W].")
    valid_mask = valid_mask.bool()
    target = teacher.detach().float().masked_fill(~valid_mask[:, None], 0.0)
    valid_mask = valid_mask & (torch.linalg.vector_norm(target, dim=1) > eps)
    prediction = F.normalize(student.float(), p=2, dim=1, eps=eps)
    target = F.normalize(target, p=2, dim=1, eps=eps)
    distance = 1.0 - (prediction * target).sum(dim=1).clamp(-1.0, 1.0)
    distance = distance.masked_fill(~valid_mask, 0.0)
    return distance.sum() / valid_mask.sum().clamp_min(1)


def _spatial_energy(student, teacher, valid):
    """Compare the spatial maps of descriptor magnitudes on every second coarse cell."""
    target = torch.linalg.vector_norm(teacher[:, :, ::2, ::2].float(), dim=1)
    valid = valid[:, ::2, ::2] & (target > 1e-6)
    target = target.masked_fill(~valid, 0).flatten(1)
    response = torch.linalg.vector_norm(student[:, :, ::2, ::2].float(), dim=1)
    response = response.masked_fill(~valid, 0).flatten(1)
    distance = 1 - F.cosine_similarity(response, target, dim=1, eps=1e-6).clamp(-1, 1)
    nonempty = valid.flatten(1).any(dim=1)
    return distance.masked_fill(~nonempty, 0).sum() / nonempty.sum().clamp_min(1)


def _local_affinity(student, teacher, valid):
    """Match horizontal/vertical descriptor cosines on every second coarse cell."""
    target = teacher[:, :, ::2, ::2].float()
    valid = valid[:, ::2, ::2] & (torch.linalg.vector_norm(target, dim=1) > 1e-6)
    target = F.normalize(target, dim=1, eps=1e-6)
    student = F.normalize(student[:, :, ::2, ::2].float(), dim=1, eps=1e-6)
    errors, counts = [], []
    def adjacent_cosine(descriptors, axis, size):
        return (descriptors.narrow(axis, 0, size) * descriptors.narrow(axis, 1, size)).sum(1)

    for axis in (-1, -2):
        size = student.shape[axis] - 1
        edge = valid.narrow(axis, 0, size) & valid.narrow(axis, 1, size)
        error = (adjacent_cosine(student, axis, size) - adjacent_cosine(target, axis, size)).square()
        errors.append(error.masked_fill(~edge, 0).sum())
        counts.append(edge.sum())
    return sum(errors) / sum(counts).clamp_min(1)


def _cross_view_loss(mode, students, targets, masks, batch):
    """Distill similarities only at known correspondences and four nearby distractors."""
    b, i, j = (batch[key] for key in ("spv_b_ids", "spv_i_ids", "spv_j_ids"))
    w0 = students[0].shape[-1]
    h1, w1 = students[1].shape[-2:]
    # Sample a regular grid in the source, indexing the same coarse cells as DGIM.
    x0, y0 = i % w0, i // w0
    anchors = (x0 % 4 == 1) & (y0 % 4 == 1)
    b, i, j = b[anchors], i[anchors], j[anchors]
    offsets = j.new_tensor([[0, 0], [-4, 0], [4, 0], [0, -4], [0, 4]])
    x = j[:, None] % w1 + offsets[:, 0]
    y = j[:, None] // w1 + offsets[:, 1]
    inside = (x >= 0) & (x < w1) & (y >= 0) & (y < h1)
    candidates = y.clamp(0, h1 - 1) * w1 + x.clamp(0, w1 - 1)
    source_valid = masks[0].flatten(1)[b, i]
    valid = inside & source_valid[:, None] & masks[1].flatten(1)[b[:, None], candidates]
    gt = batch["conf_matrix_gt"][b[:, None], i[:, None], candidates].bool()
    valid[:, 1:] &= ~gt[:, 1:]

    def descriptors(pair):
        source = pair[0].flatten(2).transpose(1, 2)[b, i].float()
        dest = pair[1].flatten(2).transpose(1, 2)[b[:, None], candidates].float()
        return source, dest

    source, dest = descriptors(targets)
    valid &= (source.norm(dim=1, keepdim=True) > 1e-6) & (dest.norm(dim=2) > 1e-6)
    teacher_scores = F.cosine_similarity(source[:, None], dest, dim=-1, eps=1e-6)
    source, dest = descriptors(students)
    student_scores = F.cosine_similarity(source[:, None], dest, dim=-1, eps=1e-6)
    teacher_margin = teacher_scores[:, :1] - teacher_scores[:, 1:]
    if mode == "cross_view_margin":
        reliable = valid[:, :1] & valid[:, 1:] & (teacher_margin > 0)
        student_margin = student_scores[:, :1] - student_scores[:, 1:]
        error = F.relu(teacher_margin - student_margin)
        return error.masked_fill(~reliable, 0).sum() / reliable.sum().clamp_min(1)

    # Only transfer the candidate distribution when the teacher ranks GT first.
    reliable = valid[:, 0] & valid[:, 1:].any(1) & ((teacher_margin > 0) | ~valid[:, 1:]).all(1)

    def log_distribution(scores):
        return F.log_softmax((scores / 0.2).masked_fill(~valid, -1e4), dim=1)

    t, s = log_distribution(teacher_scores), log_distribution(student_scores)
    divergence = (t.exp() * (t - s)).sum(1).clamp_min(0)
    return divergence.masked_fill(~reliable, 0).sum() / reliable.sum().clamp_min(1)


def distillation_loss(mode, projection, batch):
    """Use pre-interaction /8 features and pre-aligned cached targets from both views."""
    if not all(f"teacher_{field}{v}" in batch for field in ("feature", "mask") for v in (0, 1)):
        raise ValueError("Teacher supervision is active but cached features are absent. "
                         "Prepare the teacher cache, or start a separate --no-teacher run.")
    targets = [batch[f"teacher_feature{v}"].detach() for v in (0, 1)]
    masks = [batch[f"teacher_mask{v}"].bool() for v in (0, 1)]
    students = [projection(batch[f"backbone_c{v}"]) for v in (0, 1)]
    if mode in ("cross_view_margin", "cross_view_distribution"):
        return _cross_view_loss(mode, students, targets, masks, batch)
    loss_fn = {"pointwise_cosine": masked_cosine_feature_loss, "spatial_energy": _spatial_energy,
               "local_affinity": _local_affinity}[mode]
    return 0.5 * (loss_fn(students[0], targets[0], masks[0])
                  + loss_fn(students[1], targets[1], masks[1]))
