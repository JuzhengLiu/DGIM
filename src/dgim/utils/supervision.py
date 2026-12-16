from loguru import logger

import torch
import torch.nn.functional as F
from einops import repeat
from einops.einops import rearrange
from kornia.utils import create_meshgrid

from .geometry import warp_kpts, warp_kpts_fine

##############  ↓  Coarse-Level supervision  ↓  ##############


@torch.no_grad()
def mask_pts_at_padded_regions(grid_pt, mask):
    """For megadepth dataset, zero-padding exists in images"""
    mask = repeat(mask, 'n h w -> n (h w) c', c=2)
    grid_pt[~mask.bool()] = 0
    return grid_pt


@torch.no_grad()
def spvs_coarse(data, config):
    """
    Update:
        data (dict): {
            "conf_matrix_gt": [N, hw0, hw1],
            'spv_b_ids': [M]
            'spv_i_ids': [M]
            'spv_j_ids': [M]
            'spv_w_pt0_i': [N, hw0, 2], in original image resolution
            'spv_pt1_i': [N, hw1, 2], in original image resolution
        }

    NOTE:
        - for scannet dataset, there are 3 kinds of resolution {i, c, f}
        - for megadepth dataset, there are 4 kinds of resolution {i, i_resize, c, f}
    """
    # 1. misc
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    scale = config['DGIM']['RESOLUTION'][0]
    scale0 = scale * data['scale0'][:, None] if 'scale0' in data else scale
    scale1 = scale * data['scale1'][:, None] if 'scale1' in data else scale
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    # 2. warp grids
    # create kpts in meshgrid and resize them to image resolution
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = scale0 * grid_pt0_c
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = scale1 * grid_pt1_c

    # Use a finite placeholder for padded coordinates; GT validity is masked below.
    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])

    # warp kpts bi-directionally and resize them to coarse-level resolution
    # (no depth consistency check, since it leads to worse results experimentally)
    # (unhandled edge case: points with 0-depth will be warped to the left-up corner)
    _, w_pt0_i = warp_kpts(grid_pt0_i, data['T_0to1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['T_1to0'])
    w_pt0_c = w_pt0_i / scale1
    w_pt1_c = w_pt1_i / scale0

    # 3. nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].round().long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].round().long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # Keep the union of in-bounds forward and reverse matches. A valid match
    # at grid index zero has the same status as every other image point.
    def inside_grid(points, width, height):
        x, y = points.unbind(-1)
        return (x >= 0) & (x < width) & (y >= 0) & (y < height)

    b0, i = torch.where(inside_grid(w_pt0_c_round, w1, h1))
    b1, j = torch.where(inside_grid(w_pt1_c_round, w0, h0))
    conf_matrix_gt = torch.zeros(N, h0 * w0, h1 * w1, device=device)
    conf_matrix_gt[b0, i, nearest_index1[b0, i]] = 1
    conf_matrix_gt[b1, nearest_index0[b1, j], j] = 1
    if 'mask0' in data:
        # Zeroing padded coordinates above is insufficient for a translated
        # homography: (0,0) can warp into the valid image. Exclude padded pairs
        # before sampling the ground-truth windows for fine supervision.
        conf_matrix_gt.masked_fill_(~data['mask0'].flatten(-2)[..., None], 0)
        conf_matrix_gt.masked_fill_(~data['mask1'].flatten(-2)[:, None], 0)

    b_ids, i_ids, j_ids = conf_matrix_gt.nonzero(as_tuple=True)

    data.update({'conf_matrix_gt': conf_matrix_gt})

    # Keep empty ground truth empty. Training can still sample real predictions.
    if len(b_ids) == 0:
        logger.warning("No groundtruth coarse match found for pair ids: {}", data['pair_id'])

    data.update({
        'spv_b_ids': b_ids,
        'spv_i_ids': i_ids,
        'spv_j_ids': j_ids
    })

    # 6. save intermediate results (for fast fine-level computation)
    data.update({
        'spv_w_pt0_i': w_pt0_i,
        'spv_pt1_i': grid_pt1_i
    })


def compute_supervision_coarse(data, config):
    spvs_coarse(data, config)


##############  ↓  Fine-Level supervision  ↓  ##############


@torch.no_grad()
def spvs_fine(data, config):
    """
    Args:
        data (dict): {
            'b_ids': [M]
            'i_ids': [M]
            'j_ids': [M]
        }

    Update:
        data (dict): {
            conf_matrix_f_gt: [N, W_f^2, W_f^2], in original image resolution
            }

    """
    # 1. misc
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    scale = config['DGIM']['RESOLUTION'][1]
    unit_scale = data['image0'].new_full((N, 1, 2), scale, dtype=torch.float32)
    scale0 = scale * data['scale0'][:, None] if 'scale0' in data else unit_scale
    scale1 = scale * data['scale1'][:, None] if 'scale1' in data else unit_scale
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])
    scale_f_c = config['DGIM']['RESOLUTION'][0] // config['DGIM']['RESOLUTION'][1]
    W_f = config['DGIM']['FINE_WINDOW_SIZE']
    # get coarse prediction
    b_ids, i_ids, j_ids = data['b_ids'], data['i_ids'], data['j_ids']

    if len(b_ids) == 0:
        data.update({'conf_matrix_f_gt': torch.zeros(0, W_f * W_f, W_f * W_f, device=device)})
        return

    # 2. warp grids
    # create kpts in meshgrid and resize them to image resolution
    grid_pt0_c = create_meshgrid(h0, w0, False, device).repeat(N, 1, 1,
                                                               1)  # .reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = scale0[:, None, ...] * grid_pt0_c
    grid_pt1_c = create_meshgrid(h1, w1, False, device).repeat(N, 1, 1, 1)  # .reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = scale1[:, None, ...] * grid_pt1_c

    # unfold (crop windows) all local windows
    stride_f = data['hw0_f'][0] // data['hw0_c'][0]

    def valid_windows(mask_key, height, width, indices):
        if mask_key in data:
            valid = F.interpolate(data[mask_key][:, None].float(),
                                  size=(height, width), mode='nearest')
        else:
            valid = torch.ones(N, 1, height, width, device=device)
        valid = F.unfold(valid, kernel_size=W_f, stride=stride_f,
                         padding=W_f // 2).transpose(1, 2)
        return valid[b_ids, indices].bool()

    # Unfold pads coordinates with (0,0), which is also a real image point.
    # Track validity separately so those artificial positions cannot be GT.
    valid0 = valid_windows('mask0', h0, w0, i_ids)
    if 'local_affine' in data:
        # M09 samples a subpixel target lattice. Discard taps outside the
        # active image, including fractional samples straddling padding.
        grid = data['warped_grid1']
        x, y = grid.unbind(2)
        valid1 = (x >= 0) & (x <= w1 - 1) & (y >= 0) & (y <= h1 - 1)
        if 'mask1' in data:
            mask = data['mask1']
            for ix in (x.floor(), x.ceil()):
                for iy in (y.floor(), y.ceil()):
                    cx = (ix.long() // stride_f).clamp(0, mask.shape[2] - 1)
                    cy = (iy.long() // stride_f).clamp(0, mask.shape[1] - 1)
                    valid1 &= mask[b_ids[:, None], cy, cx]
    else:
        valid1 = valid_windows('mask1', h1, w1, j_ids)

    grid_pt0_i = rearrange(grid_pt0_i, 'n h w c -> n c h w')
    grid_pt0_i = F.unfold(grid_pt0_i, kernel_size=(W_f, W_f), stride=stride_f, padding=W_f // 2)
    grid_pt0_i = rearrange(grid_pt0_i, 'n (c ww) l -> n l ww c', ww=W_f ** 2)
    grid_pt0_i = grid_pt0_i[b_ids, i_ids]

    if 'local_affine' in data:
        grid_pt1_i = data['warped_grid1'] * scale1[b_ids]
    else:
        grid_pt1_i = rearrange(grid_pt1_i, 'n h w c -> n c h w')
        grid_pt1_i = F.unfold(grid_pt1_i, kernel_size=(W_f, W_f), stride=stride_f, padding=W_f // 2)
        grid_pt1_i = rearrange(grid_pt1_i, 'n (c ww) l -> n l ww c', ww=W_f ** 2)
        grid_pt1_i = grid_pt1_i[b_ids, j_ids]

    # warp kpts bi-directionally and resize them to fine-level resolution
    # (no depth consistency check
    # (unhandled edge case: points with 0-depth will be warped to the left-up corner)
    _, w_pt0_i = warp_kpts_fine(grid_pt0_i, data['T_0to1'], b_ids)
    _, w_pt1_i = warp_kpts_fine(grid_pt1_i, data['T_1to0'], b_ids)
    w_pt0_f = w_pt0_i / scale1[b_ids]
    w_pt1_f = w_pt1_i / scale0[b_ids]

    mkpts0_c_scaled_to_f = torch.stack(
        [i_ids % data['hw0_c'][1], i_ids // data['hw0_c'][1]],
        dim=1) * scale_f_c - W_f // 2
    mkpts1_c_scaled_to_f = torch.stack(
        [j_ids % data['hw1_c'][1], j_ids // data['hw1_c'][1]],
        dim=1) * scale_f_c - W_f // 2

    w_pt0_f = w_pt0_f - mkpts1_c_scaled_to_f[:, None, :]
    w_pt1_f = w_pt1_f - mkpts0_c_scaled_to_f[:, None, :]
    if 'local_affine' in data:
        # Map the projected source back to canonical target-window indices.
        # LocalAffine bounds guarantee det(A) >= 0.6; no dense solve needed.
        affine = data['local_affine']
        a, b, tx = affine[:, 0:1].unbind(2)
        c, d, ty = affine[:, 1:2].unbind(2)
        x, y = (w_pt0_f - W_f // 2).unbind(2)
        x, y = x - tx, y - ty
        inv = torch.stack((d * x - b * y, a * y - c * x), dim=2)
        w_pt0_f = inv / (a * d - b * c)[..., None] + W_f // 2

    # 3. check if mutual nearest neighbor
    w_pt0_f_round = w_pt0_f[:, :, :].round().long()
    w_pt1_f_round = w_pt1_f[:, :, :].round().long()
    M = w_pt0_f.shape[0]

    nearest_index1 = w_pt0_f_round[..., 0] + w_pt0_f_round[..., 1] * W_f
    nearest_index0 = w_pt1_f_round[..., 0] + w_pt1_f_round[..., 1] * W_f

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)

    inside0 = ~out_bound_mask(w_pt0_f_round, W_f, W_f)
    inside1 = ~out_bound_mask(w_pt1_f_round, W_f, W_f)
    nearest_index1[~inside0] = 0
    nearest_index0[~inside1] = 0

    loop_back = nearest_index0.gather(1, nearest_index1)
    correct_0to1 = loop_back == torch.arange(W_f * W_f, device=device)[None].repeat(M, 1)
    correct_0to1 &= inside0 & inside1.gather(1, nearest_index1)
    correct_0to1 &= valid0 & valid1.gather(1, nearest_index1)

    # 4. construct a gt conf_matrix
    conf_matrix_f_gt = torch.zeros(M, W_f * W_f, W_f * W_f, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]
    conf_matrix_f_gt[b_ids, i_ids, j_ids] = 1

    data.update({'conf_matrix_f_gt': conf_matrix_f_gt})


def compute_supervision_fine(data, config):
    spvs_fine(data, config)
