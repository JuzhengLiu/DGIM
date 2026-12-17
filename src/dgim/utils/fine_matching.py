from contextlib import nullcontext
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config.fine_study import LOCAL_GEOMETRY, P20_STUDIES


class FineMatching(nn.Module):
    """FineMatching with s2d paradigm"""

    def __init__(self, config):
        super().__init__()
        self.temperature = config['fine']['dsmax_temperature']
        self.W_f = config['fine_window_size']
        self.fine_thr = config['fine']['thr']
        self.no_grad_match = config['fine'].get('no_grad_match', False)
        dim_f = config['backbone']['block_dims'][0]
        self.subpixel_mlp = nn.Sequential(nn.Linear(2 * dim_f, 2 * dim_f, bias=False),
                                          nn.LeakyReLU(inplace=True),
                                          nn.Linear(2 * dim_f, 4, bias=False))
        self.study = config.get('fine_study', {})
        self.mode = self.study.get('mode', '')
        self.candidate_thr = self.fine_thr
        if self.mode in (*LOCAL_GEOMETRY, 'M02', 'D14', 'M05'):
            from .fine_geometry import FineGeometry
            self.candidate_thr = self.fine_thr * 0.5
            with torch.random.fork_rng(devices=[]):
                self.geometry = FineGeometry({**self.study, 'threshold': self.fine_thr})
        if self.mode in ('M03', 'M08', 'M09', 'M10'):
            from .fine_refinement import FineRefinement
            with torch.random.fork_rng(devices=[]):
                self.refinement = FineRefinement(self.study, dim_f)
        if self.mode == 'L3':
            # Include every peak that the bounded log-odds correction can promote.
            self.quality_limit = self.study['quality_limit']
            self.candidate_thr *= math.exp(-self.quality_limit)
            with torch.random.fork_rng(devices=[]):
                self.quality_head = nn.Sequential(
                    nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
            nn.init.zeros_(self.quality_head[-1].weight)
            nn.init.zeros_(self.quality_head[-1].bias)

    def _calibrate_norm(self, features):
        """L4. Shrink descriptor norms toward the non-padding median in each window."""
        with torch.no_grad():
            norms = torch.linalg.vector_norm(features, dim=-1, dtype=torch.float32)
            valid = norms > 0
            middle = (valid.sum(1, keepdim=True) - 1).clamp_min(0) // 2
            median = norms.masked_fill(~valid, torch.inf).sort(dim=1).values.gather(1, middle)
            factor = 1. + self.study['norm_alpha'] * (median / norms.clamp_min(1e-8) - 1.)
            factor = factor.clamp(self.study['norm_min'], self.study['norm_max'])
        return features * factor.masked_fill(~valid, 1.).to(features.dtype).unsqueeze(-1)

    @torch.no_grad()
    def _quality_features(self, confidence, b, i, j, data):
        """L3. All eight cues are available at inference, including both coarse directions."""
        c = confidence[b].float()
        rows = torch.arange(len(b), device=b.device)
        peak, runner = c.flatten(1).topk(2, dim=1).values.unbind(1)
        row_gap = peak - c[rows, i, :].topk(2, dim=1).values[:, 1]
        col_gap = peak - c[rows, :, j].topk(2, dim=1).values[:, 1]
        probs = c / c.sum((1, 2), keepdim=True)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum((1, 2)) / math.log(c.shape[1] ** 2)
        ids = tuple(data[key][b] for key in ('b_ids', 'i_ids', 'j_ids'))
        fwd, rev = data['conf_matrix_0_to_1'][ids], data['conf_matrix_1_to_0'][ids]
        return torch.stack([peak, runner, peak - runner, row_gap, col_gap, entropy,
                            torch.maximum(fwd, rev), torch.minimum(fwd, rev)], dim=1)

    @staticmethod
    def _quality_loss(logits, src, dst, b, pair, changed, data):
        # The geometry provides labels only. Exclude injected GT windows, which
        # are unavailable during inference, and supervise both sides of the cutoff.
        with torch.no_grad(), torch.autocast(device_type=src.device.type, enabled=False):
            src_h = torch.cat([src.float(), torch.ones_like(src[:, :1]).float()], dim=1)
            projected = (data['T_0to1'][pair].float() @ src_h.unsqueeze(-1)).squeeze(-1)
            z = projected[:, 2]
            residual = (projected[:, :2] - dst.float() * z[:, None]).norm(dim=1)
            valid = ~data['gt_mask'][b] & (z.abs() > 1e-10)
            good = residual <= 5. * z.abs()
            pos, neg = valid & good, valid & ~good
            data.setdefault('guide_stats', {}).update(
                quality_good=pos.sum().float(), quality_bad=neg.sum().float(),
                quality_changed_fraction=(valid & changed).sum().float() / valid.sum().clamp_min(1))
        # Class balancing prevents a positive bias from the large inlier majority.
        loss = F.binary_cross_entropy_with_logits(logits, good.float(), reduction='none')
        return 0.5 * sum((loss * mask).sum() / mask.sum().clamp_min(1) for mask in (pos, neg))

    def forward(self, feat_f0_unfold, feat_f1_unfold, data):
        """
        Args:
            feat_f0_unfold (torch.Tensor): [M, WW, C]
            feat_f1_unfold (torch.Tensor): [M, WW, C]
            data (dict)
        Update:
            data (dict):{
                'expec_f' (torch.Tensor): [M, 3],
                'mkpts0_f' (torch.Tensor): [M, 2],
                'mkpts1_f' (torch.Tensor): [M, 2]}
        """
        M, WW, C = feat_f0_unfold.shape
        if not self.training and data.get('count_fine_windows') and self.mode in P20_STUDIES:
            # No ground truth enters the matcher. Empty inputs are also counted.
            data['fine_trace'] = {}

        # corner case: if no coarse matches found
        if M == 0 and not self.training:
            data.update({
                'mkpts0_f': data['mkpts0_c'],
                'mkpts1_f': data['mkpts1_c'],
                'mconf_f': torch.zeros(0, device=feat_f0_unfold.device),
            })
            return

        # Only the similarity branch is amplitude-calibrated. The subpixel
        # regressor always receives the original FPN descriptors.
        features = (feat_f0_unfold, feat_f1_unfold)
        if self.mode == 'L4':
            features = tuple(self._calibrate_norm(f) for f in features)
        feat_f0, feat_f1 = map(lambda feat: feat / feat.shape[-1] ** .5,
                               features)
        sim_matrix = torch.einsum("nlc,nsc->nls", feat_f0,
                                  feat_f1) / self.temperature
        if self.mode == 'M10':
            sim_matrix = self.refinement.structure(sim_matrix, data)

        conf_matrix_fine = F.softmax(sim_matrix, 1) * F.softmax(sim_matrix, 2)
        data.update({'conf_matrix_fine': conf_matrix_fine})

        # The original no_grad scope covers selection and the offset MLP.
        # Keep the confidence matrix above differentiable for the fine loss.
        with torch.no_grad() if self.no_grad_match else nullcontext():
            data.update(**self.get_fine_match(conf_matrix_fine, feat_f0_unfold, feat_f1_unfold, data))

    def get_fine_match(self, conf_matrix_fine, feat_f0_unfold, feat_f1_unfold, data):
        """
        Args:
            conf_matrix_fine (torch.Tensor): [M, WW, WW]
            feat_f0_unfold (torch.Tensor): [M, WW, C]
            feat_f1_unfold (torch.Tensor): [M, WW, C]
            data (dict)
        Update:
            data (dict):{
                'm_bids' (torch.Tensor): [M]
                'expec_f' (torch.Tensor): [M, 3],
                'mkpts0_f' (torch.Tensor): [M, 2],
                'mkpts1_f' (torch.Tensor): [M, 2]}
        """
        W_f = self.W_f

        # Discrete selection is detached in both variants.
        if self.mode == 'M03':
            b_ids, i_ids, j_ids, mconf = self.refinement.select(
                conf_matrix_fine, feat_f0_unfold, feat_f1_unfold, data, self.candidate_thr)
        else:
            b_ids, i_ids, j_ids, mconf = self._select_matches(conf_matrix_fine)
        # 4. update with matches in original image resolution

        # indices from coarse matches
        b_ids_c, i_ids_c, j_ids_c = data['b_ids'], data['i_ids'], data['j_ids']

        # scale (coarse level / fine-level)
        scale_f_c = data['hw0_f'][0] // data['hw0_c'][0]

        # coarse level matches scaled to fine-level (1/2)
        mkpts0_c_scaled_to_f = torch.stack(
            [i_ids_c % data['hw0_c'][1], torch.div(i_ids_c, data['hw0_c'][1], rounding_mode='trunc')],
            dim=1) * scale_f_c

        mkpts1_c_scaled_to_f = torch.stack(
            [j_ids_c % data['hw1_c'][1], torch.div(j_ids_c, data['hw1_c'][1], rounding_mode='trunc')],
            dim=1) * scale_f_c

        # updated b_ids after second thresholding
        updated_b_ids = b_ids_c[b_ids]

        # scales (image res / fine level)
        scale = data['hw0_i'][0] / data['hw0_f'][0]
        scale0 = scale * data['scale0'][updated_b_ids] if 'scale0' in data else scale
        scale1 = scale * data['scale1'][updated_b_ids] if 'scale1' in data else scale

        # fine-level discrete matches on window coordiantes
        mkpts0_f_window = torch.stack(
            [i_ids % W_f, torch.div(i_ids, W_f, rounding_mode='trunc')],
            dim=1)

        mkpts1_f_window = torch.stack(
            [j_ids % W_f, torch.div(j_ids, W_f, rounding_mode='trunc')],
            dim=1)

        # sub-pixel refinement
        sub_ref = self.subpixel_mlp(torch.cat([feat_f0_unfold[b_ids, i_ids],
                                               feat_f1_unfold[b_ids, j_ids]], dim=-1))
        if self.mode == 'M08':
            sub_ref = self.refinement.offset(sub_ref, conf_matrix_fine, b_ids, i_ids, j_ids)
        # Pixel coordinates stay FP32 even when feature extraction uses FP16:
        # adding a subpixel offset to a large half-precision index loses detail.
        sub_ref0, sub_ref1 = torch.chunk(sub_ref.float(), 2, dim=-1)
        sub_ref0 = torch.tanh(sub_ref0) * 0.5
        sub_ref1 = torch.tanh(sub_ref1) * 0.5

        # final sub-pixel matches by (coarse-level + fine-level windowed + sub-pixel refinement)
        mkpts0_f_train = (mkpts0_c_scaled_to_f[b_ids] + mkpts0_f_window - (W_f // 2) + sub_ref0) * scale0
        mkpts1_f_train = (mkpts1_c_scaled_to_f[b_ids] + mkpts1_f_window - (W_f // 2) + sub_ref1) * scale1
        if self.mode == 'M09':
            mkpts1_f_train = self.refinement.warp_target(
                mkpts1_c_scaled_to_f[b_ids], b_ids, j_ids, sub_ref1, scale1, data)
        if self.mode == 'M08' and self.training:
            self.refinement.offset_loss(mkpts0_f_train, mkpts1_f_train, b_ids, data)
        mkpts0_f = mkpts0_f_train.clone().detach()
        mkpts1_f = mkpts1_f_train.clone().detach()

        if self.mode in (*LOCAL_GEOMETRY, 'M02', 'D14', 'M05'):
            if self.mode in ('M02', 'D14', 'N04', 'N05'):
                data['study_windows'] = (feat_f0_unfold, feat_f1_unfold)
            adjusted = self.geometry(conf_matrix_fine, b_ids, i_ids, j_ids, mconf, mkpts0_f, mkpts1_f, data)
            data.pop('study_windows', None)
            mconf = adjusted.detach().masked_fill(adjusted.detach() <= self.fine_thr, 0.)
        if self.mode == 'M06' and self.training:
            from src.losses.window_precision import precision_loss
            data['study_aux'] = precision_loss(conf_matrix_fine[b_ids, i_ids, j_ids], b_ids,
                                               mkpts0_f, mkpts1_f, data, self.fine_thr, self.study)
            mconf = mconf.masked_fill(mconf <= self.fine_thr, 0.)
        if self.mode == 'L3':
            cues = self._quality_features(conf_matrix_fine, b_ids, i_ids, j_ids, data)
            logits = self.quality_head(cues.to(self.quality_head[0].weight.dtype)).squeeze(1).float()
            # Equivalent to sigmoid(logit(p) + delta), exactly p for the zero head.
            multiplier = (self.quality_limit * logits.detach().tanh()).exp()
            p = mconf.float()
            mconf = p * multiplier / (1. + p * (multiplier - 1.))
            mconf = mconf.masked_fill(mconf <= self.fine_thr, 0.)
            if self.training:
                changed = (p > self.fine_thr) != (mconf > 0)
                data['quality_loss'] = self._quality_loss(
                    logits, mkpts0_f, mkpts1_f, b_ids, updated_b_ids, changed, data)
        if self.training and self.mode in ('L2', 'L6'):
            # Selection is discrete but the auxiliary loss needs differentiable peaks.
            data['fine_window_ids'] = b_ids
            data['fine_peak_scores'] = conf_matrix_fine[b_ids, i_ids, j_ids]
        if data.get('count_fine_windows'):
            data['retained_windows'] = b_ids[mconf != 0].unique().numel()
            if not self.training and self.mode in P20_STUDIES:
                data['fine_trace'] = dict(win=b_ids, i=i_ids, j=j_ids, src=mkpts0_f, dst=mkpts1_f,
                                          kept=mconf != 0, threshold=self.fine_thr)
                if self.mode == 'M03':
                    data['fine_trace']['near'] = self.refinement.near

        # These matches are the current prediction (for visualization)
        fine_matches = {
            'm_bids': b_ids_c[b_ids[mconf != 0]],
            'mkpts0_f': mkpts0_f[mconf != 0],
            'mkpts1_f': mkpts1_f[mconf != 0],
            'mconf_f': mconf[mconf != 0],
            'mkpts0_f_train': mkpts0_f_train[mconf != 0],
            'mkpts1_f_train': mkpts1_f_train[mconf != 0]
        }

        return fine_matches

    @torch.no_grad()
    def _select_matches(self, conf_matrix_fine):
        confidence = conf_matrix_fine.detach()
        threshold = 0. if self.training and self.mode == 'M06' else self.candidate_thr
        mask = confidence > threshold
        mask = mask & (confidence == confidence.amax(dim=[1, 2], keepdim=True))
        mask_v, all_j_ids = mask.max(dim=2)
        b_ids, i_ids = torch.where(mask_v)
        j_ids = all_j_ids[b_ids, i_ids]
        return b_ids, i_ids, j_ids, confidence[b_ids, i_ids, j_ids]
