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


class LocalAffine(nn.Module):
    """M09. Predict a bounded local warp from quarter-scale context."""

    def __init__(self, width):
        super().__init__()
        self.reduce = conv1x1(width, 12)
        self.predict = nn.Sequential(nn.Linear(25 * 25, 64), nn.SiLU(), nn.Linear(64, 6))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)
        coords = torch.arange(25)
        self.register_buffer('offsets', torch.stack((coords % 5, coords // 5), 1) - 2, persistent=False)

    def context(self, quarter, pair, ids):
        # A five-cell quarter-resolution patch spans twice the nominal fine window.
        x = F.normalize(self.reduce(quarter), dim=1, eps=1.e-5)
        x = F.unfold(x, kernel_size=5, stride=2, padding=2).transpose(1, 2)
        return x[pair, ids].reshape(-1, 12, 25)

    def forward(self, x0, x1, fine1, data, stride):
        pair, src, dst = (data[k] for k in ('b_ids', 'i_ids', 'j_ids'))
        a, b = self.context(x0, pair, src), self.context(x1, pair, dst)
        corr = a.transpose(1, 2) @ b
        raw = self.predict(corr.flatten(1)).float().tanh().reshape(-1, 2, 3)
        # Each linear entry shifts by at most 0.2. The warp is nonsingular.
        affine = raw * raw.new_tensor([.2, .2, 1.25]) + raw.new_tensor([[1, 0, 0], [0, 1, 0]])
        m = data['hw1_c'][1]
        center = torch.stack((dst % m, dst // m), 1) * stride
        xy = self.offsets.float() @ affine[:, :, :2].transpose(1, 2)
        xy = xy + (center + affine[:, :, 2])[:, None]
        data.update(local_affine=affine, warped_grid1=xy)
        if self.training:
            shift = affine[:, :, 2].detach().abs().sum() / max(2 * len(pair), 1)
            data.setdefault('guide_stats', {})['affine_shift'] = shift
        return self.sample(fine1, pair, xy)

    @staticmethod
    def sample(feature, pair, xy):
        # Gather only the four taps at the requested coordinates. This avoids
        # CUDA grid_sample's nondeterministic backward and duplicating maps.
        h, w = feature.shape[-2:]
        pixels = feature.flatten(2).transpose(1, 2)
        base = xy.floor().long()
        fx, fy = (xy - base).unbind(2)
        values = 0.
        for dx, wx in ((0, 1. - fx), (1, fx)):
            for dy, wy in ((0, 1. - fy), (1, fy)):
                x = base[..., 0] + dx
                y = base[..., 1] + dy
                valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
                idx = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
                weights = (valid * wx * wy).to(feature.dtype)
                values = values + pixels[pair[:, None], idx] * weights[..., None]
        return values


def self_similarity(feature, pairs, indices, stride):
    """M10. Compact directional self-similarity; flat regions have little weight."""
    batch, width, h, w = feature.shape
    # Pool channels first to keep the eight local comparisons inexpensive.
    grouped = feature.reshape(batch, min(8, width), -1, h, w).mean(2)
    x = F.normalize(grouped, dim=1, eps=1.e-5)
    coords = torch.arange(h, device=x.device)[:, None], torch.arange(w, device=x.device)
    channels = []
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        yy, xx = coords[0] + dy, coords[1] + dx
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        similarity = (x * torch.roll(x, (-dy, -dx), dims=(2, 3))).sum(1)
        channels.append(similarity.masked_fill(~inside, 1.))
    desc = torch.stack(channels, dim=1)
    desc = desc - desc.mean(1, keepdim=True)
    desc = desc / (desc.square().sum(1, keepdim=True) + .04).sqrt()
    patches = F.unfold(desc, kernel_size=5, padding=2, stride=stride)
    return patches.transpose(1, 2)[pairs, indices].reshape(-1, 8, 25).transpose(1, 2)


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
        if self.mode == 'M09':
            with torch.random.fork_rng(devices=[]):
                self.affine = LocalAffine(block_dims[1])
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
            if self.mode == 'M09':
                x2_0, x2_1 = x2.chunk(2, dim=0)

        else:  # handle different input shapes
            feat_c0, feat_c1 = rearrange(feat_c0, 'b (h w) c -> b c h w', h=data['hw0_c'][0]), rearrange(feat_c1, 'b (h w) c -> b c h w', h=data['hw1_c'][0])  # 1/8 feat
            x2_0, x2_1 = data['feats_x2_0'], data['feats_x2_1']  # 1/4 feat
            x1_0, x1_1 = data['feats_x1_0'], data['feats_x1_1']  # 1/2 feat
            del data['feats_x2_0'], data['feats_x1_0'], data['feats_x2_1'], data['feats_x1_1']

            # 1. fine feature extraction
            feat_f0, feat_f1 = self.inter_fpn(feat_c0, x2_0, x1_0, stride), self.inter_fpn(feat_c1, x2_1, x1_1, stride)

        if self.training and self.mode in ('L7', 'L8'):
            data.update(fine_map0=feat_f0, fine_map1=feat_f1)
        if self.mode == 'M10':
            data['self_similarity'] = (
                self_similarity(feat_f0, data['b_ids'], data['i_ids'], stride),
                self_similarity(feat_f1, data['b_ids'], data['j_ids'], stride))

        # 2. unfold(crop) all local windows
        feat_f0 = F.unfold(feat_f0, kernel_size=(W, W), stride=stride, padding=W//2)
        feat_f0 = rearrange(feat_f0, 'n (c ww) l -> n l ww c', ww=W**2)
        if self.mode == 'M09':
            src = feat_f0[data['b_ids'], data['i_ids']]
            return src, self.affine(x2_0, x2_1, feat_f1, data, stride)
        feat_f1 = F.unfold(feat_f1, kernel_size=(W, W), stride=stride, padding=W//2)
        feat_f1 = rearrange(feat_f1, 'n (c ww) l -> n l ww c', ww=W**2)

        # 3. select only the predicted matches
        feat_f0 = feat_f0[data['b_ids'], data['i_ids']]  # [n, ww, cf]
        feat_f1 = feat_f1[data['b_ids'], data['j_ids']]

        return feat_f0, feat_f1
