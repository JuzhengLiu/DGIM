import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution without padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class FinePreprocess(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config
        block_dims = config['backbone']['block_dims']
        self.W = self.config['fine_window_size']
        self.fine_d_model = block_dims[0]

        self.layer3_outconv = conv1x1(block_dims[2], block_dims[2])
        self.layer2_outconv = conv1x1(block_dims[1], block_dims[2])
        self.layer2_outconv2 = nn.Sequential(
            conv3x3(block_dims[2], block_dims[2]),
            nn.BatchNorm2d(block_dims[2]),
            nn.LeakyReLU(),
            conv3x3(block_dims[2], block_dims[1]),
        )
        self.layer1_outconv = conv1x1(block_dims[0], block_dims[1])
        self.layer1_outconv2 = nn.Sequential(
            conv3x3(block_dims[1], block_dims[1]),
            nn.BatchNorm2d(block_dims[1]),
            nn.LeakyReLU(),
            conv3x3(block_dims[1], block_dims[0]),
        )

        self._reset_parameters()
        study = config.get('fine_study', {})
        self.mode = study.get('mode', '')
        if self.mode == 'L5':
            self.fusion_limit = study['fusion_limit']
            # Keep initialization of the following subpixel MLP unchanged.
            with torch.random.fork_rng(devices=[]):
                self.fusion_gate = nn.Conv2d(3, 1, 1)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.zeros_(self.fusion_gate.bias)

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.kaiming_normal_(p, mode="fan_out", nonlinearity="relu")

    @staticmethod
    @torch.no_grad()
    def _fusion_statistics(shallow, deep):
        # Compute RMS over channels and a 3x3 neighborhood, pooling only
        # one channel per branch at 1/2 resolution.
        def response(x):
            norm = torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32)
            power = norm.square() / x.size(1)
            return F.avg_pool2d(power, 3, 1, 1, count_include_pad=False).sqrt()

        s, d = response(shallow), response(deep)
        return torch.cat([s.log1p(), d.log1p(), (d - s) / (d + s + 1e-6)], dim=1)

    def inter_fpn(self, feat_c, x2, x1, stride):
        feat_c = self.layer3_outconv(feat_c)
        feat_c = F.interpolate(feat_c, scale_factor=2., mode='bilinear', align_corners=False)

        x2 = self.layer2_outconv(x2)
        x2 = self.layer2_outconv2(x2+feat_c)
        x2 = F.interpolate(x2, scale_factor=2., mode='bilinear', align_corners=False)

        x1 = self.layer1_outconv(x1)
        if self.mode == 'L5':
            cues = self._fusion_statistics(x1, x2)
            gate = self.fusion_gate(cues.to(self.fusion_gate.weight.dtype))
            x2 = x2 * (1. + self.fusion_limit * gate.tanh())
        x1 = self.layer1_outconv2(x1+x2)
        # x1 = F.interpolate(x1, scale_factor=2., mode='bilinear', align_corners=False)
        return x1

    def forward(self, feat_c0, feat_c1, data):
        W = self.W
        stride = data['hw0_f'][0] // data['hw0_c'][0]

        data.update({'W': W})
        # All training ranks must execute the FPN, including its SyncBatchNorms.
        if not self.training and data['b_ids'].numel() == 0:
            feat0 = feat_c0.new_empty((0, self.W**2, self.fine_d_model))
            feat1 = feat_c1.new_empty((0, self.W**2, self.fine_d_model))
            return feat0, feat1

        if data['hw0_i'] == data['hw1_i']:
            feat_c = rearrange(torch.cat([feat_c0, feat_c1], 0), 'b (h w) c -> b c h w', h=data['hw0_c'][0])  # 1/8 feat
            x2 = data['feats_x2']  # 1/4 feat
            x1 = data['feats_x1']  # 1/2 feat
            del data['feats_x2'], data['feats_x1']

            # 1. fine feature extraction
            x1 = self.inter_fpn(feat_c, x2, x1, stride)
            feat_f0, feat_f1 = torch.chunk(x1, 2, dim=0)

        else:  # handle different input shapes
            feat_c0, feat_c1 = rearrange(feat_c0, 'b (h w) c -> b c h w', h=data['hw0_c'][0]), rearrange(feat_c1, 'b (h w) c -> b c h w', h=data['hw1_c'][0])  # 1/8 feat
            x2_0, x2_1 = data['feats_x2_0'], data['feats_x2_1']  # 1/4 feat
            x1_0, x1_1 = data['feats_x1_0'], data['feats_x1_1']  # 1/2 feat
            del data['feats_x2_0'], data['feats_x1_0'], data['feats_x2_1'], data['feats_x1_1']

            # 1. fine feature extraction
            feat_f0, feat_f1 = self.inter_fpn(feat_c0, x2_0, x1_0, stride), self.inter_fpn(feat_c1, x2_1, x1_1, stride)

        if self.training and self.mode in ('L7', 'L8'):
            data.update(fine_map0=feat_f0, fine_map1=feat_f1)

        # 2. unfold(crop) all local windows
        feat_f0 = F.unfold(feat_f0, kernel_size=(W, W), stride=stride, padding=W//2)
        feat_f0 = rearrange(feat_f0, 'n (c ww) l -> n l ww c', ww=W**2)
        feat_f1 = F.unfold(feat_f1, kernel_size=(W, W), stride=stride, padding=W//2)
        feat_f1 = rearrange(feat_f1, 'n (c ww) l -> n l ww c', ww=W**2)

        # 3. select only the predicted matches
        feat_f0 = feat_f0[data['b_ids'], data['i_ids']]  # [n, ww, cf]
        feat_f1 = feat_f1[data['b_ids'], data['j_ids']]

        return feat_f0, feat_f1
