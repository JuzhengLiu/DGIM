"""Single-module interventions on DGIM's RepVGG and LSNet pyramids."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UnsignedOrientation(nn.Module):
    """A polarity-invariant structure tensor sampled at the stem convolution centers."""

    def __init__(self, channels):
        super().__init__()
        sobel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8
        self.register_buffer('sobel', torch.stack((sobel, sobel.T)).unsqueeze(1))
        self.project = nn.Conv2d(2, channels, 1, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, gray):
        # Replication preserves polarity at image borders, including for I -> 1-I.
        padded = F.pad(gray.float(), (1, 1, 1, 1), mode='replicate')
        gx, gy = F.conv2d(padded, self.sobel.float()).split(1, dim=1)
        xx, yy = gx.square(), gy.square()
        tensor = torch.cat((xx - yy, 2 * gx * gy, xx + yy), dim=1)
        local = F.avg_pool2d(tensor, 3, stride=2, padding=1, count_include_pad=False)
        direction = (local[:, :2] / (local[:, 2:] + 1e-6)).to(gray.dtype)
        # Scale the small kernel, avoiding an additional full-width stem activation.
        return F.conv2d(direction, self.project.weight * self.scale)


class CrossScaleChannelGate(nn.Module):
    """Use each image's valid shallow and middle features to modulate its middle map."""

    def __init__(self, shallow, middle):
        super().__init__()
        self.reduce = nn.Linear(shallow + middle, 16)
        self.expand = nn.Linear(16, middle)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    @staticmethod
    def pool(features, mask):
        if mask is None:
            return features.mean(dim=(2, 3))
        weights = F.interpolate(mask[:, None].float(), size=features.shape[-2:], mode='nearest')
        weights = weights.flatten(2)
        weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1)
        return torch.bmm(features.flatten(2), weights.to(features.dtype).transpose(1, 2)).squeeze(2)

    def forward(self, shallow, middle, mask):
        pooled = torch.cat((self.pool(shallow, mask), self.pool(middle, mask)), dim=1)
        gains = 2 * torch.sigmoid(self.expand(F.relu(self.reduce(pooled))))
        return middle * gains[:, :, None, None]


class WeakLowPass(nn.Module):
    """Blend centered binomial filtering into the input of the stride-2 block."""

    def __init__(self, channels, blend=0.25):
        super().__init__()
        self.blend = blend
        taps = torch.tensor([1., 2., 1.]) / 4
        kernel = torch.outer(taps, taps).expand(channels, 1, 3, 3).contiguous()
        self.register_buffer('kernel', kernel)

    def forward(self, x):
        smooth = F.conv2d(x, self.kernel, padding=1, groups=x.shape[1])
        # Normalize truncated kernels at the image edges without shifting their centers.
        support = F.conv2d(x.new_ones((1, 1, *x.shape[-2:])), self.kernel[:1], padding=1)
        return (1 - self.blend) * x + self.blend * (smooth / support)


class DepthwiseContext(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.filter = nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return F.conv2d(x, self.filter.weight * self.scale, padding=3, groups=self.filter.groups)
