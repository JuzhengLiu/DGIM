"""Grayscale DGIM pyramids with alternative stride-eight CNN blocks.

The block designs are adapted from InceptionNeXt, PKINet-v2, FasterNet and
MambaOut. All four use the same dense shallow pyramid and eight coarse blocks.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .repvgg_edits import CrossScaleChannelGate, DepthwiseContext, WeakLowPass


def conv_stage(inp, out, stride):
    return nn.Sequential(nn.Conv2d(inp, out, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(out), nn.ReLU(inplace=True))


def init_conv(module):
    if isinstance(module, nn.Conv2d):
        # A depthwise kernel sees only one channel, independent of stage width.
        mode = 'fan_in' if module.groups != 1 else 'fan_out'
        nn.init.kaiming_normal_(module.weight, mode=mode, nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def channel_mlp(width, hidden=None):
    hidden = 3 * width if hidden is None else hidden
    return nn.Sequential(nn.Conv2d(width, hidden, 1), nn.GELU(),
                         nn.Conv2d(hidden, width, 1))


class InceptionNeXtBlock(nn.Module):
    def __init__(self, width, hidden=None, layer_scale=1e-6):
        super().__init__()
        branch = width // 8
        self.splits = (width - 3 * branch, branch, branch, branch)
        self.square = nn.Conv2d(branch, branch, 3, padding=1, groups=branch)
        self.horizontal = nn.Conv2d(branch, branch, (1, 11), padding=(0, 5), groups=branch)
        self.vertical = nn.Conv2d(branch, branch, (11, 1), padding=(5, 0), groups=branch)
        self.norm = nn.BatchNorm2d(width)
        self.mlp = channel_mlp(width, hidden)
        self.scale = nn.Parameter(torch.full((width, 1, 1), layer_scale))

    def forward(self, x):
        skip, square, horizontal, vertical = x.split(self.splits, dim=1)
        mixed = torch.cat((skip, self.square(square), self.horizontal(horizontal),
                           self.vertical(vertical)), dim=1)
        return x + self.scale * self.mlp(self.norm(mixed))


class PolyKernelBlock(nn.Module):
    """Four full-width, linear DW+BN branches with the same center pixel."""

    def __init__(self, width):
        super().__init__()
        self.spatial = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, (h, w), padding=(h // 2, w // 2),
                                    groups=width, bias=False), nn.BatchNorm2d(width))
            for h, w in ((3, 3), (7, 7), (1, 11), (11, 1)))
        self.mlp = channel_mlp(width)
        self.scale = nn.Parameter(torch.full((width, 1, 1), 1e-6))
        self.fused_spatial = None

    def forward(self, x):
        if self.fused_spatial is None:
            mixed = self.spatial[0](x)
            for index in range(1, len(self.spatial)):
                mixed = mixed + self.spatial[index](x)
        else:
            mixed = self.fused_spatial(x)
        return x + self.scale * self.mlp(mixed)

    @torch.no_grad()
    def switch_to_deploy(self):
        if self.fused_spatial is not None:
            return
        # Center each branch on the same 11x11 lattice before adding kernels.
        kernels, biases = [], []
        for conv, bn in self.spatial:
            folded = nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
            h, w = conv.kernel_size
            px, py = (11 - w) // 2, (11 - h) // 2
            kernels.append(F.pad(folded.weight, (px, px, py, py)))
            biases.append(folded.bias)
        width = self.scale.size(0)
        fused = nn.Conv2d(width, width, 11, padding=5, groups=width).to(self.scale)
        fused.weight.copy_(torch.stack(kernels).sum(0))
        fused.bias.copy_(torch.stack(biases).sum(0))
        self.fused_spatial = fused.eval()
        del self.spatial


class FasterNetBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.partial = width // 4
        self.spatial = nn.Conv2d(self.partial, self.partial, 3, padding=1, bias=False)
        self.mlp = nn.Sequential(nn.Conv2d(width, 3 * width, 1, bias=False),
                                 nn.BatchNorm2d(3 * width), nn.ReLU(inplace=True),
                                 nn.Conv2d(3 * width, width, 1, bias=False))

    def forward(self, x):
        spatial, skip = x.split((self.partial, x.size(1) - self.partial), dim=1)
        return x + self.mlp(torch.cat((self.spatial(spatial), skip), dim=1))


class MambaOutBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.expand = nn.Conv2d(width, 4 * width, 1)
        self.spatial = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.project = nn.Conv2d(2 * width, width, 1)

    def forward(self, x):
        h = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        gate, skip, spatial = self.expand(h).split((2 * self.width, self.width, self.width), dim=1)
        mixed = F.gelu(gate) * torch.cat((skip, self.spatial(spatial)), dim=1)
        return x + self.project(mixed)


BLOCKS = {'InceptionNeXt': InceptionNeXtBlock, 'PKIv2': PolyKernelBlock,
          'FasterNet': FasterNetBlock, 'MambaOut': MambaOutBlock}


class CoarseCNN(nn.Module):
    def __init__(self, config, block=None, *, stage_factory=None, variant=None):
        super().__init__()
        if tuple(config['block_dims']) != (128, 196, 256):
            raise ValueError('The experimental DGIM pyramids require BLOCK_DIMS=[128,196,256].')
        self.half_res = nn.Sequential(conv_stage(1, 64, 2), conv_stage(64, 128, 1),
                                      conv_stage(128, 128, 1))
        self.quarter_res = nn.Sequential(conv_stage(128, 196, 2), conv_stage(196, 196, 1),
                                         conv_stage(196, 196, 1))
        self.down = conv_stage(196, 384, 2)
        self.output = nn.Sequential(nn.Conv2d(384, 256, 1, bias=False), nn.BatchNorm2d(256))
        # Initialize shared modules before consuming the block-specific RNG stream.
        self.apply(init_conv)
        self.recompute_blocks = stage_factory is not None
        if stage_factory is None:
            self.blocks = nn.Sequential(*(block(384) for _ in range(8)))
            self.blocks.apply(init_conv)
        else:
            self.blocks = stage_factory(384)
        # Add each intervention only after the entire reference LSNet is initialized.
        combined = variant == 'LSNetAAContextGate'
        self.gate = CrossScaleChannelGate(128, 196) if combined or variant == 'LSNetCrossScale' else None
        self.lowpass = WeakLowPass(196, blend=0.125) if combined or variant == 'LSNetAntiAlias' else None
        if combined:
            # Mirror R4 at the penultimate /8 block, before the local mixer's SE.
            mixer = self.blocks[-2].mix
            mixer.context = DepthwiseContext(mixer.square.conv.in_channels)

    def forward(self, x, mask=None):
        x1 = self.half_res(x)
        x2 = self.quarter_res(x1)
        if self.gate is not None:
            x2 = self.gate(x1, x2, mask)
        # Blur only the decimation path, retaining sharp features for fine matching.
        x = self.down(self.lowpass(x2) if self.lowpass is not None else x2)
        if self.recompute_blocks and self.training and torch.is_grad_enabled():
            from .coarse_studies import checkpoint_block
            for block in self.blocks:
                x = checkpoint_block(block, x)
        else:
            x = self.blocks(x)
        coarse = self.output(x)
        return {'feats_c': coarse, 'feats_f': None, 'feats_x2': x2, 'feats_x1': x1}
