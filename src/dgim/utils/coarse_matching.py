import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange
from src.config.fine_study import LOCAL_GEOMETRY
from src.losses.coarse_study import coarse_study, stratified_windows
from src.losses.decision_guidance import PROTECTION_MODES, RANK_MODES, guide_windows, rank_loss, rescue_loss, set_protection_weights

INF = 1e9


def mask_border(m, b: int, v):
    """ Mask borders with value
    Args:
        m (torch.Tensor): [N, H0, W0, H1, W1]
        b (int)
        v (m.dtype)
    """
    if b <= 0:
        return

    m[:, :b] = v
    m[:, :, :b] = v
    m[:, :, :, :b] = v
    m[:, :, :, :, :b] = v
    m[:, -b:] = v
    m[:, :, -b:] = v
    m[:, :, :, -b:] = v
    m[:, :, :, :, -b:] = v


def mask_border_with_padding(m, bd, v, p_m0, p_m1):
    if bd <= 0:
        return

    m[:, :bd] = v
    m[:, :, :bd] = v
    m[:, :, :, :bd] = v
    m[:, :, :, :, :bd] = v

    h0s, w0s = p_m0.sum(1).max(-1)[0].int(), p_m0.sum(-1).max(-1)[0].int()
    h1s, w1s = p_m1.sum(1).max(-1)[0].int(), p_m1.sum(-1).max(-1)[0].int()
    for b_idx, (h0, w0, h1, w1) in enumerate(zip(h0s, w0s, h1s, w1s)):
        m[b_idx, h0 - bd:] = v
        m[b_idx, :, w0 - bd:] = v
        m[b_idx, :, :, h1 - bd:] = v
        m[b_idx, :, :, :, w1 - bd:] = v


def compute_max_candidates(p_m0, p_m1):
    """Compute the max candidates of all pairs within a batch

    Args:
        p_m0, p_m1 (torch.Tensor): padded masks
    """
    h0s, w0s = p_m0.sum(1).max(-1)[0], p_m0.sum(-1).max(-1)[0]
    h1s, w1s = p_m1.sum(1).max(-1)[0], p_m1.sum(-1).max(-1)[0]
    max_cand = torch.sum(
        torch.min(torch.stack([h0s * w0s, h1s * w1s], -1), -1)[0])
    return max_cand


class CoarseMatching(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # general config
        self.thr = config['thr']
        self.border_rm = config['border_rm']
        # -- # for trainig fine-level DGIM
        self.train_coarse_percent = config['train_coarse_percent']
        self.train_pad_num_gt_min = config['train_pad_num_gt_min']

        self.temperature = config['dsmax_temperature']

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        """
        Args:
            feat0 (torch.Tensor): [N, L, C]
            feat1 (torch.Tensor): [N, S, C]
            data (dict)
            mask_c0 (torch.Tensor): [N, L] (optional)
            mask_c1 (torch.Tensor): [N, S] (optional)
        Update:
            data (dict): {
                'b_ids' (torch.Tensor): [M'],
                'i_ids' (torch.Tensor): [M'],
                'j_ids' (torch.Tensor): [M'],
                'gt_mask' (torch.Tensor): [M'],
                'mkpts0_c' (torch.Tensor): [M, 2],
                'mkpts1_c' (torch.Tensor): [M, 2],
                'mconf' (torch.Tensor): [M]}
            NOTE: M' != M during training.
        """
        # normalize
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1]**.5,
                               [feat_c0, feat_c1])

        # Keep masking and softmax in FP32: -1e9 is not representable in FP16.
        sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0,
                                  feat_c1).float() / self.temperature
        if mask_c0 is not None:
            sim_matrix.masked_fill_(
                ~(mask_c0[..., None] * mask_c1[:, None]).bool(),
                -INF)

        conf_matrix_0_to_1 = F.softmax(sim_matrix, 2)
        conf_matrix_1_to_0 = F.softmax(sim_matrix, 1)
        data.update({'conf_matrix_0_to_1': conf_matrix_0_to_1,
                     'conf_matrix_1_to_0': conf_matrix_1_to_0})

        # predict coarse matches from conf_matrix
        data.update(**self.get_coarse_match(conf_matrix_0_to_1, conf_matrix_1_to_0, data))
        if self.training and data.get('fine_mode') in ('M04', 'M12', 'D15', 'D16'):
            coarse_study(data, feat_c0, feat_c1, self.temperature, self.thr)
        if self.training and data.get('guide_mode') in RANK_MODES:
            data['decision_rank_loss'] = rank_loss(data, feat_c0, feat_c1, self.temperature)
            if data['guide_mode'] == 'decision_rank_rescue':
                data['decision_rescue_loss'] = rescue_loss(data, feat_c0, feat_c1, self.temperature,
                                                         self.thr, self.border_rm)

    @torch.no_grad()
    def get_coarse_match(self, conf_matrix_0_to_1, conf_matrix_1_to_0, data):
        """
        Args:
            conf_matrix_0_to_1 (torch.Tensor): [N, L, S]
            conf_matrix_1_to_0 (torch.Tensor): [N, L, S]
            data (dict): with keys ['hw0_i', 'hw1_i', 'hw0_c', 'hw1_c']
        Returns:
            coarse_matches (dict): {
                'b_ids' (torch.Tensor): [M'],
                'i_ids' (torch.Tensor): [M'],
                'j_ids' (torch.Tensor): [M'],
                'gt_mask' (torch.Tensor): [M'],
                'm_bids' (torch.Tensor): [M],
                'mkpts0_c' (torch.Tensor): [M, 2],
                'mkpts1_c' (torch.Tensor): [M, 2],
                'mconf' (torch.Tensor): [M]}
        """
        axes_lengths = {
            'h0c': data['hw0_c'][0],
            'w0c': data['hw0_c'][1],
            'h1c': data['hw1_c'][0],
            'w1c': data['hw1_c'][1]
        }
        _device = conf_matrix_0_to_1.device

        # 1. confidence thresholding
        mask = torch.logical_or(
            (conf_matrix_0_to_1 > self.thr) * (conf_matrix_0_to_1 == conf_matrix_0_to_1.max(dim=2, keepdim=True)[0]),
            (conf_matrix_1_to_0 > self.thr) * (conf_matrix_1_to_0 == conf_matrix_1_to_0.max(dim=1, keepdim=True)[0]))

        mask = rearrange(mask, 'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c',
                         **axes_lengths)
        if 'mask0' not in data:
            mask_border(mask, self.border_rm, False)
        else:
            mask_border_with_padding(mask, self.border_rm, False,
                                     data['mask0'], data['mask1'])
        mask = rearrange(mask, 'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)',
                         **axes_lengths)

        # 2. find all valid coarse matches
        b_ids, i_ids, j_ids = mask.nonzero(as_tuple=True)
        if self.training and data.get('guide_mode') in PROTECTION_MODES:
            set_protection_weights(data, b_ids, i_ids, j_ids)

        mconf = torch.maximum(conf_matrix_0_to_1[b_ids, i_ids, j_ids],
                              conf_matrix_1_to_0[b_ids, i_ids, j_ids])
        if data.get('fine_mode') in LOCAL_GEOMETRY:
            # The graph must not see sampled or injected GT windows.
            data['full_coarse_ids'] = (b_ids, i_ids, j_ids, mconf)

        # 3. Random sampling of training samples for fine-level SwinFTR
        # (optional) pad samples with gt coarse-level matches
        if self.training:
            # NOTE:
            # The sampling is performed across all pairs in a batch without manually balancing
            # #samples for fine-level increases w.r.t. batch_size
            if 'mask0' not in data:
                num_candidates_max = mask.size(0) * max(
                    mask.size(1), mask.size(2))
            else:
                num_candidates_max = compute_max_candidates(
                    data['mask0'], data['mask1'])
            num_gt = len(data['spv_b_ids'])
            num_matches_train = int(num_candidates_max * self.train_coarse_percent)
            if num_gt:
                num_matches_train = max(1, num_matches_train)
            min_gt = min(self.train_pad_num_gt_min, num_matches_train) if num_gt else 0
            pred_budget = num_matches_train - min_gt
            num_matches_pred = len(b_ids)
            paired_seed = data.get('window_sampling_seed')
            # The number of predicted windows depends on the backbone. Keep the
            # GT draw independent of that count and of other training batches.
            pred_rng = gt_rng = None
            if paired_seed is not None:
                pred_rng = torch.Generator(device=_device).manual_seed(2 * paired_seed)
                gt_rng = torch.Generator(device=_device).manual_seed(2 * paired_seed + 1)
            if data.get('fine_mode') == 'M07':
                pred_indices = stratified_windows(data, b_ids, i_ids, j_ids, mconf, conf_matrix_0_to_1,
                                                  conf_matrix_1_to_0, self.thr, pred_budget, pred_rng)
                b_ids, i_ids, j_ids, mconf = (v[pred_indices] for v in (b_ids, i_ids, j_ids, mconf))
            elif num_matches_pred > pred_budget:
                pred_indices = torch.randint(num_matches_pred, (pred_budget,), device=_device, generator=pred_rng)
                b_ids, i_ids, j_ids, mconf = (v[pred_indices] for v in (b_ids, i_ids, j_ids, mconf))
            if num_gt:
                # Fill the remaining windows with genuine homography correspondences.
                gt_indices = torch.randint(num_gt, (num_matches_train - len(b_ids),), device=_device, generator=gt_rng)
                if 'window_teacher_prob' in data:
                    gt_indices = guide_windows(data, gt_indices)
                b_ids = torch.cat((b_ids, data['spv_b_ids'][gt_indices]))
                i_ids = torch.cat((i_ids, data['spv_i_ids'][gt_indices]))
                j_ids = torch.cat((j_ids, data['spv_j_ids'][gt_indices]))
                mconf = torch.cat((mconf, mconf.new_zeros(gt_indices.shape)))

        # These matches select patches that feed into fine-level network
        coarse_matches = {'b_ids': b_ids, 'i_ids': i_ids, 'j_ids': j_ids}

        # 4. Update with matches in original image resolution
        scale = data['hw0_i'][0] / data['hw0_c'][0]
        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1 = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack(
            [i_ids % data['hw0_c'][1], torch.div(i_ids, data['hw0_c'][1], rounding_mode='trunc')],
            dim=1) * scale0
        mkpts1_c = torch.stack(
            [j_ids % data['hw1_c'][1], torch.div(j_ids, data['hw1_c'][1], rounding_mode='trunc')],
            dim=1) * scale1

        # These matches is the current prediction (for visualization)
        coarse_matches.update({
            'gt_mask': mconf == 0,
            'm_bids': b_ids[mconf != 0],  # mconf == 0 => gt matches
            'mkpts0_c': mkpts0_c[mconf != 0],
            'mkpts1_c': mkpts1_c[mconf != 0],
            'mconf': mconf[mconf != 0]
        })

        return coarse_matches
