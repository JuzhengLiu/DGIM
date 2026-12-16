from contextlib import nullcontext

import torch
import torch.nn as nn
from einops.einops import rearrange

from .backbone import build_backbone
from .dgim_module import LocalFeatureTransformer, FinePreprocess
from .utils.coarse_matching import CoarseMatching
from .utils.fine_matching import FineMatching


def reparameter(matcher):
    """Convert an evaluation matcher to its inference convolution structure."""
    if matcher.training:
        raise RuntimeError('Call matcher.eval() before reparameter(matcher).')
    if hasattr(matcher.backbone, 'switch_to_deploy'):
        matcher.backbone.switch_to_deploy()
    else:
        # The legacy RepVGG wrapper exposes conversion on individual blocks.
        for module in list(matcher.backbone.modules()):
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    for modules in [matcher.fine_preprocess.layer2_outconv2, matcher.fine_preprocess.layer1_outconv2]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    return matcher


class DGIM(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Misc
        self.config = config

        # Modules
        seed = config.get('shared_head_seed', -1)
        # Models are built on CPU. Separate initialization from data sampling
        # and reset the common head's stream after the variable-size backbone.
        with torch.random.fork_rng(devices=[]) if seed >= 0 else nullcontext():
            if seed >= 0:
                torch.default_generator.manual_seed(seed)
            self.backbone = build_backbone(config)
            if seed >= 0:
                torch.default_generator.manual_seed(seed)
            self.dgim_coarse = LocalFeatureTransformer(config)
            self.coarse_matching = CoarseMatching(config['match_coarse'])
            self.fine_preprocess = FinePreprocess(config)
            self.fine_matching = FineMatching(config)

    def _extract(self, image, *masks):
        if self.config['backbone_type'] in ('RepVGGCrossScale', 'LSNetCrossScale', 'LSNetAAContextGate') and masks[0] is not None:
            mask = masks[0] if len(masks) == 1 else torch.cat(masks)
            return self.backbone(image, mask)
        return self.backbone(image)

    def forward(self, data, return_backbone=False):
        """
        Update:
            data (dict): {
                'image0': (torch.Tensor): (N, 1, H, W)
                'image1': (torch.Tensor): (N, 1, H, W)
                'mask0'(optional) : (torch.Tensor): (N, H, W) '0' indicates a padded position
                'mask1'(optional) : (torch.Tensor): (N, H, W)
            }
        When return_backbone is True, backbone_c0/backbone_c1 retain the raw
        pre-Transformer coarse features and their autograd graph for training.
        """
        # 1. Local Feature CNN
        study = self.config.get('fine_study', {})
        if study.get('mode'):
            data.update(fine_mode=study['mode'], fine_settings=study)
        data.update({
            'bs': data['image0'].size(0),
            'hw0_i': data['image0'].shape[2:], 'hw1_i': data['image1'].shape[2:]
        })

        if data['hw0_i'] == data['hw1_i']:  # faster & better BN convergence
            ret_dict = self._extract(torch.cat([data['image0'], data['image1']], dim=0),
                                     data.get('mask0'), data.get('mask1'))
            feats_c = ret_dict['feats_c']
            data.update({
                'feats_x2': ret_dict['feats_x2'],
                'feats_x1': ret_dict['feats_x1'],
            })
            (feat_c0, feat_c1) = feats_c.split(data['bs'])
        else:  # handle different input shapes
            ret_dict0 = self._extract(data['image0'], data.get('mask0'))
            ret_dict1 = self._extract(data['image1'], data.get('mask1'))
            feat_c0 = ret_dict0['feats_c']
            feat_c1 = ret_dict1['feats_c']
            data.update({
                'feats_x2_0': ret_dict0['feats_x2'],
                'feats_x1_0': ret_dict0['feats_x1'],
                'feats_x2_1': ret_dict1['feats_x2'],
                'feats_x1_1': ret_dict1['feats_x1'],
            })

        if return_backbone:
            data.update({'backbone_c0': feat_c0, 'backbone_c1': feat_c1})
        else:
            data.pop('backbone_c0', None)
            data.pop('backbone_c1', None)

        mul = self.config['resolution'][0] // self.config['resolution'][1]
        data.update({
            'hw0_c': feat_c0.shape[2:], 'hw1_c': feat_c1.shape[2:],
            'hw0_f': [feat_c0.shape[2] * mul, feat_c0.shape[3] * mul],
            'hw1_f': [feat_c1.shape[2] * mul, feat_c1.shape[3] * mul]
        })

        # 2. coarse-level dgim module
        mask_c0 = mask_c1 = None  # mask is useful in training
        if 'mask0' in data:
            mask_c0, mask_c1 = data['mask0'], data['mask1']
        feat_c0, feat_c1 = self.dgim_coarse(feat_c0, feat_c1, mask_c0, mask_c1)

        # 3. match coarse-level
        feat_c0 = rearrange(feat_c0, 'n c h w -> n (h w) c')
        feat_c1 = rearrange(feat_c1, 'n c h w -> n (h w) c')

        if 'mask0' in data:
            mask_c0, mask_c1 = data['mask0'].flatten(-2), data['mask1'].flatten(-2)
        self.coarse_matching(feat_c0, feat_c1, data, mask_c0=mask_c0, mask_c1=mask_c1)

        # 4. fine-level refinement
        feat_f0_unfold, feat_f1_unfold = self.fine_preprocess(feat_c0, feat_c1, data)

        # 5. match fine-level
        self.fine_matching(feat_f0_unfold, feat_f1_unfold, data)

    def load_state_dict(self, state_dict, *args, **kwargs):
        for k in list(state_dict.keys()):
            if k.startswith('matcher.'):
                state_dict[k.replace('matcher.', '', 1)] = state_dict.pop(k)
        return super().load_state_dict(state_dict, *args, **kwargs)
