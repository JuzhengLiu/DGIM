import torch.nn as nn
from .repvgg import create_RepVGG
from .repvgg_edits import CrossScaleChannelGate, DepthwiseContext, UnsignedOrientation, WeakLowPass


REPVGG_NAMES = ('RepVGG', 'RepVGGOrientation', 'RepVGGCrossScale', 'RepVGGAntiAlias', 'RepVGGContext')


class RepVGG_8_2_align(nn.Module):
    """
    RepVGG backbone, output resolution are 1/8 and 1.
    Each block has 2 layers.
    """

    def __init__(self, config, variant='RepVGG'):
        super().__init__()
        backbone = create_RepVGG(False)

        self.layer0, self.layer1, self.layer2, self.layer3 = backbone.stage0, backbone.stage1, backbone.stage2, backbone.stage3

        for layer in [self.layer0, self.layer1, self.layer2, self.layer3]:
            for m in layer.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

        # Construct variations after the entire common backbone has been initialized.
        self.variant = variant
        if variant == 'RepVGGOrientation':
            self.orientation = UnsignedOrientation(self.layer0.out_channels)
        elif variant == 'RepVGGCrossScale':
            self.gate = CrossScaleChannelGate(self.layer1[-1].out_channels, self.layer2[-1].out_channels)
        elif variant == 'RepVGGAntiAlias':
            self.lowpass = WeakLowPass(self.layer2[-1].out_channels)
        elif variant == 'RepVGGContext':
            block = self.layer3[-2]
            block.context = DepthwiseContext(block.in_channels)

    def forward(self, x, mask=None):
        out = self.layer0(x) # 1/2
        if self.variant == 'RepVGGOrientation':
            out = out + self.orientation(x)
        for module in self.layer1:
            out = module(out) # 1/2
        x1 = out
        for module in self.layer2:
            out = module(out) # 1/4
        x2 = out
        if self.variant == 'RepVGGCrossScale':
            x2 = self.gate(x1, x2, mask)
        out = self.lowpass(x2) if self.variant == 'RepVGGAntiAlias' else x2
        for module in self.layer3:
            out = module(out) # 1/8
        x3 = out

        return {'feats_c': x3, 'feats_f': None, 'feats_x2': x2, 'feats_x1': x1}
