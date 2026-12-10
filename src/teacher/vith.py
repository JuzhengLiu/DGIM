"""Frozen DINOv3 ViT-H+/16 final patch descriptors for the paired teacher pilot."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from src.teacher.cache import STRIDE


PATCH = 16


def load_teacher(source_dir, checkpoint, device):
    source_dir = Path(source_dir).resolve()
    sys.path.insert(0, str(source_dir))
    from dinov3.hub.backbones import dinov3_vith16plus

    model = dinov3_vith16plus(pretrained=False)
    state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def extract_last_layer(model, image, image_mask, device):
    gray = image.unsqueeze(0).to(device)
    if image_mask is None:
        image_mask = torch.ones(image.shape[-2:], dtype=torch.bool)
    valid = image_mask.to(device)
    h, w = image.shape[-2:]
    pad = (0, (-w) % PATCH, 0, (-h) % PATCH)
    gray = F.pad(gray, pad)
    valid = F.pad(valid, pad, value=False)
    mean = gray.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = gray.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rgb = (gray - mean) / std  # Broadcast the same clean gray image to RGB.
    (feature,) = model.get_intermediate_layers(rgb, n=1, reshape=True, norm=True)
    native_valid = F.avg_pool2d(valid[None, None].float(), PATCH, PATCH)[0, 0] == 1
    return feature[0], native_valid


def align_patch_grid(feature, native_valid, image_hw):
    """Sample native patch centers (16i+7.5) at DGIM grid centers (8i)."""
    height, width = feature.shape[-2:]
    origin = (PATCH - 1) / 2
    y = (torch.arange(image_hw[0] // STRIDE, device=feature.device) * STRIDE - origin) / PATCH
    x = (torch.arange(image_hw[1] // STRIDE, device=feature.device) * STRIDE - origin) / PATCH
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    grid = torch.stack((2 * (xx + 0.5) / width - 1, 2 * (yy + 0.5) / height - 1), -1)[None]
    support = F.grid_sample(native_valid[None, None].float(), grid, align_corners=False)[0, 0]
    valid = (support >= 1 - 1e-6) & (xx >= 0) & (xx <= width-1) & (yy >= 0) & (yy <= height-1)
    aligned = F.grid_sample(feature[None].float(), grid, align_corners=False)[0]
    return aligned.masked_fill_(~valid.unsqueeze(0), 0).to(torch.float16), valid
