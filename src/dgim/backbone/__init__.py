from .backbone import REPVGG_NAMES, RepVGG_8_2_align
from .coarse_studies import STUDY_STAGES
from .experimental import BLOCKS, CoarseCNN
from .repvit import RepViT_8_2


LSNET_VARIANTS = ('LSNetAntiAlias', 'LSNetCrossScale', 'LSNetAAContextGate')
BACKBONE_NAMES = {name.lower(): name for name in
                  (*REPVGG_NAMES, 'RepViT', 'RepViT14', *BLOCKS, *STUDY_STAGES, *LSNET_VARIANTS)}


def build_backbone(config):
    if config['align_corner'] is not False:
        raise ValueError(f"DGIM.ALIGN_CORNER {config['align_corner']} not supported.")
    if tuple(config['resolution']) != (8, 2):
        raise ValueError(f"DGIM.RESOLUTION {config['resolution']} not supported.")
    if config['backbone_type'] in REPVGG_NAMES:
        return RepVGG_8_2_align(config['backbone'], config['backbone_type'])
    if config['backbone_type'] == 'RepViT':
        return RepViT_8_2(config['backbone'])
    if config['backbone_type'] == 'RepViT14':
        return RepViT_8_2(config['backbone'], coarse_blocks=14)
    if config['backbone_type'] in BLOCKS:
        return CoarseCNN(config['backbone'], BLOCKS[config['backbone_type']])
    if config['backbone_type'] in LSNET_VARIANTS:
        return CoarseCNN(config['backbone'], stage_factory=STUDY_STAGES['LSNet'],
                         variant=config['backbone_type'])
    if config['backbone_type'] in STUDY_STAGES:
        return CoarseCNN(config['backbone'], stage_factory=STUDY_STAGES[config['backbone_type']])
    raise ValueError(f"DGIM.BACKBONE_TYPE {config['backbone_type']} not supported.")
