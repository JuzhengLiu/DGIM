"""Stride-eight backbone experiments sharing DGIM's grayscale feature pyramid.

Architectural references:
  InceptionNeXt (CVPR 2024), github.com/sail-sg/inceptionnext
  Strip R-CNN (AAAI 2026), github.com/HVision-NKU/Strip-R-CNN
  MogaNet (ICLR 2024), github.com/Westlake-AI/MogaNet
  LSNet (CVPR 2025), github.com/THU-MIG/lsnet
"""
from contextlib import contextmanager, nullcontext
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .experimental import InceptionNeXtBlock, init_conv
from .repvit import ConvBN, SqueezeExcite


@contextmanager
def _recompute_batchnorm(block):
    # Matching numerical forward/backward operations also reproduces the batch
    # statistics. Give the recomputation private buffers so it cannot update
    # the running statistics used at inference a second time.
    saved = []
    for bn in block.modules():
        if isinstance(bn, nn.BatchNorm2d):
            current = (bn.running_mean, bn.running_var, bn.num_batches_tracked)
            saved.append((bn, current))
            bn.running_mean, bn.running_var, bn.num_batches_tracked = (t.clone() for t in current)
    try:
        yield
    finally:
        for bn, current in saved:
            bn.running_mean, bn.running_var, bn.num_batches_tracked = current


def checkpoint_block(block, x):
    return checkpoint(block, x, use_reentrant=False, preserve_rng_state=False,
                      context_fn=lambda: (nullcontext(), _recompute_batchnorm(block)))


def inception_stage(width, kernel=None, start=0, layer_scale=1e-6):
    stage = nn.Sequential(*(InceptionNeXtBlock(width, hidden=1440, layer_scale=layer_scale)
                            for _ in range(8)))
    stage.apply(init_conv)
    # Initialize the common architecture first so changing a spatial kernel
    # cannot change the initial values of other filters, norms or FFNs.
    if kernel is not None:
        channels = width // 8
        for block in list(stage)[start:]:
            for name in ('horizontal', 'vertical'):
                conv = nn.Conv2d(channels, channels, kernel, padding=kernel // 2, groups=channels)
                init_conv(conv)
                setattr(block, name, conv)
    return stage


def channel_scale(channels, initial):
    return nn.Parameter(torch.full((channels, 1, 1), initial))


def depthwise(width, kernel, dilation=1):
    return nn.Conv2d(width, width, kernel, padding=(kernel // 2) * dilation,
                     dilation=dilation, groups=width)


class StripBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.spatial_norm = nn.BatchNorm2d(width)
        self.spatial_in = nn.Conv2d(width, width, 1)
        self.strip = nn.Sequential(
            depthwise(width, 5),
            nn.Conv2d(width, width, (1, 19), padding=(0, 9), groups=width),
            nn.Conv2d(width, width, (19, 1), padding=(9, 0), groups=width),
            nn.Conv2d(width, width, 1))
        self.spatial_out = nn.Conv2d(width, width, 1)
        self.ffn = nn.Sequential(nn.BatchNorm2d(width), nn.Conv2d(width, 816, 1),
                                 depthwise(816, 3), nn.GELU(), nn.Conv2d(816, width, 1))
        self.spatial_scale = channel_scale(width, 1e-2)
        self.ffn_scale = channel_scale(width, 1e-2)

    def forward(self, x):
        normalized = self.spatial_norm(x)
        value = F.gelu(self.spatial_in(normalized))
        mixed = self.spatial_out(value * self.strip(value))
        x = x + self.spatial_scale * (normalized + mixed)
        return x + self.ffn_scale * self.ffn(x)


class MogaBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.parts = (width // 8, 3 * width // 8, width // 2)
        self.spatial_norm = nn.BatchNorm2d(width)
        self.spatial_in = nn.Conv2d(width, width, 1)
        self.spatial_decomp = channel_scale(width, 1e-5)
        self.base = depthwise(width, 5)
        self.medium = depthwise(self.parts[1], 5, dilation=2)
        self.large = depthwise(self.parts[2], 7, dilation=3)
        self.value = nn.Conv2d(width, width, 1)
        self.gate = nn.Conv2d(width, width, 1)
        self.spatial_out = nn.Conv2d(width, width, 1)
        self.spatial_scale = channel_scale(width, 1e-5)
        self.ffn_in = nn.Sequential(nn.BatchNorm2d(width), nn.Conv2d(width, 624, 1),
                                    depthwise(624, 3), nn.GELU())
        self.reduce = nn.Conv2d(624, 1, 1)
        self.channel_decomp = channel_scale(624, 1e-5)
        self.ffn_out = nn.Conv2d(624, width, 1)
        self.ffn_scale = channel_scale(width, 1e-5)

    def forward(self, x):
        norm = self.spatial_norm(x)
        u = self.spatial_in(norm)
        u = F.silu(u + self.spatial_decomp * (u - u.mean((2, 3), keepdim=True)))
        a, b, c = self.base(u).split(self.parts, dim=1)
        v = self.value(torch.cat((a, self.medium(b), self.large(c)), dim=1))
        mixed = self.spatial_out(F.silu(self.gate(u)) * F.silu(v))
        x = x + self.spatial_scale * (norm + mixed)
        h = self.ffn_in(x)
        h = h + self.channel_decomp * (h - F.gelu(self.reduce(h)))
        return x + self.ffn_scale * self.ffn_out(h)


def local_aggregate_reference(x, weights):
    """Differentiable CPU reference, using LSNet's channel-modulo-group layout."""
    batch, width, h, w = x.shape
    groups = weights.shape[1]
    padded = F.pad(x, (1, 1, 1, 1)).reshape(batch, width // groups, groups, h + 2, w + 2)
    out = torch.zeros_like(x).reshape(batch, width // groups, groups, h, w)
    for ky in range(3):
        for kx in range(3):
            values = padded[..., ky:ky+h, kx:kx+w]
            out = out + values * weights[:, None, :, ky*3+kx]
    return out.reshape_as(x)


class LargeSmallMixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = width // 2
        self.groups = width // 8
        self.weights = nn.Sequential(
            ConvBN(width, hidden), nn.ReLU(),
            ConvBN(hidden, hidden, 7, padding=3, groups=hidden), ConvBN(hidden, hidden), nn.ReLU(),
            nn.Conv2d(hidden, self.groups * 9, 1), nn.GroupNorm(self.groups, self.groups * 9))
        self.norm = nn.BatchNorm2d(width)

    def forward(self, x):
        b, _, h, w = x.shape
        weights = self.weights(x).reshape(b, self.groups, 9, h, w)
        if x.is_cuda:
            from .local_aggregate import local_aggregate
            value = local_aggregate(x, weights)
        else:
            value = local_aggregate_reference(x, weights)
        return x + self.norm(value)


class LocalSEMixer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.square = ConvBN(width, width, 3, padding=1, groups=width)
        self.point = ConvBN(width, width, 1, groups=width)
        self.se = SqueezeExcite(width)
        self.context = None

    def forward(self, x):
        mixed = x + self.square(x) + self.point(x)
        if self.context is not None:
            mixed = mixed + self.context(x)
        return self.se(mixed)


class LSBlock(nn.Module):
    def __init__(self, width, dynamic):
        super().__init__()
        self.mix = LargeSmallMixer(width) if dynamic else LocalSEMixer(width)
        self.ffn = nn.Sequential(ConvBN(width, 1264), nn.ReLU(), ConvBN(1264, width, zero_init=True))
        nn.init.zeros_(self.ffn[-1].bn.weight)

    def forward(self, x):
        x = self.mix(x)
        return x + self.ffn(x)


def build_stage(width, factories):
    stage = nn.Sequential(*(factory(width) for factory in factories))
    stage.apply(init_conv)
    return stage


STUDY_STAGES = {
    'InceptionWide': inception_stage,
    'InceptionShort': partial(inception_stage, kernel=3),
    'InceptionSquare': partial(inception_stage, kernel=11),
    'InceptionLocalTail': partial(inception_stage, kernel=3, start=6),
    'InceptionScale': partial(inception_stage, layer_scale=1e-4),
    'StripNet': partial(build_stage, factories=(StripBlock,) * 8),
    'MogaNet': partial(build_stage, factories=(MogaBlock,) * 8),
    'LSNet': partial(build_stage, factories=(partial(LSBlock, dynamic=False),
                                              partial(LSBlock, dynamic=True)) * 4),
}
