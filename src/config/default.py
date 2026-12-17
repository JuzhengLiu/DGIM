from yacs.config import CfgNode as CN
_CN = CN()

##############  ↓  DGIM Pipeline  ↓  ##############
_CN.DGIM = CN()
_CN.DGIM.BACKBONE_TYPE = 'RepViT'
_CN.DGIM.SHARED_HEAD_SEED = -1  # nonnegative seeds isolate backbone/head initialization for paired experiments
_CN.DGIM.ALIGN_CORNER = False
_CN.DGIM.RESOLUTION = (8, 2)

_CN.DGIM.FINE_WINDOW_SIZE = 5  # window_size in fine_level, must be odd
_CN.DGIM.FINE_CONCAT_COARSE_FEAT = True

_CN.DGIM.MP = False
_CN.DGIM.HALF = False

# 1. DGIM-backbone (local feature CNN) config
_CN.DGIM.BACKBONE = CN()
_CN.DGIM.BACKBONE.BLOCK_DIMS = [128, 196, 256]  # s1, s2, s3

# 2. DGIM-coarse module config
_CN.DGIM.COARSE = CN()
_CN.DGIM.COARSE.D_MODEL = 256  # default: 256
_CN.DGIM.COARSE.D_FFN = 256  # default: 256
_CN.DGIM.COARSE.NHEAD = 8
_CN.DGIM.COARSE.LAYER_NAMES = ['self', 'cross'] * 4
_CN.DGIM.COARSE.ATTENTION = 'linear'  # options: ['linear', 'full']
_CN.DGIM.COARSE.TEMP_BUG_FIX = True

_CN.DGIM.COARSE.AGG_SIZE0 = 2  # default: 4
_CN.DGIM.COARSE.AGG_SIZE1 = 2  # default: 4
_CN.DGIM.COARSE.AGG_SIZE = 4  # default: 4
_CN.DGIM.COARSE.NO_FLASH = False
_CN.DGIM.COARSE.ROPE = True
_CN.DGIM.COARSE.NPE = [832, 832, 832, 832]  # [832, 832, long_side, long_side] Suggest setting based on the long side of the input image, especially when the long_side > 832

# 3. Coarse-Matching config
_CN.DGIM.MATCH_COARSE = CN()
_CN.DGIM.MATCH_COARSE.THR = 0.3  # default: 0.3
_CN.DGIM.MATCH_COARSE.BORDER_RM = 2
_CN.DGIM.MATCH_COARSE.MATCH_TYPE = 'dual_softmax'  # options: ['dual_softmax, 'sinkhorn']
_CN.DGIM.MATCH_COARSE.DSMAX_TEMPERATURE = 0.1  # default: 0.1
_CN.DGIM.MATCH_COARSE.SKH_ITERS = 3
_CN.DGIM.MATCH_COARSE.SKH_INIT_BIN_SCORE = 1.0
_CN.DGIM.MATCH_COARSE.SKH_PREFILTER = False
_CN.DGIM.MATCH_COARSE.TRAIN_COARSE_PERCENT = 0.2  # training tricks: save GPU memory
_CN.DGIM.MATCH_COARSE.TRAIN_PAD_NUM_GT_MIN = 200  # training tricks: avoid DDP deadlock
_CN.DGIM.MATCH_COARSE.SPARSE_SPVS = True

# 4. DGIM-fine module config
_CN.DGIM.FINE = CN()
_CN.DGIM.FINE.D_MODEL = 128  # default: 128
_CN.DGIM.FINE.D_FFN = 128  # default: 128
_CN.DGIM.FINE.DSMAX_TEMPERATURE = 0.1
_CN.DGIM.FINE.THR = 0.1
_CN.DGIM.FINE.NO_GRAD_MATCH = False  # True reproduces no_grad over get_fine_match, including the MLP

# v30 fine matching. MODE remains empty for existing training and demo paths.
_CN.DGIM.FINE_STUDY = CN()
_CN.DGIM.FINE_STUDY.MODE = ''
_CN.DGIM.FINE_STUDY.HARD_WEIGHT = 0.02
_CN.DGIM.FINE_STUDY.HARD_K = 64
_CN.DGIM.FINE_STUDY.HARD_ERROR = 7.0
_CN.DGIM.FINE_STUDY.QUALITY_WEIGHT = 0.05
_CN.DGIM.FINE_STUDY.QUALITY_LIMIT = 0.5
_CN.DGIM.FINE_STUDY.NORM_ALPHA = 0.25
_CN.DGIM.FINE_STUDY.NORM_MIN = 0.8
_CN.DGIM.FINE_STUDY.NORM_MAX = 1.2
_CN.DGIM.FINE_STUDY.FUSION_LIMIT = 0.15
_CN.DGIM.FINE_STUDY.TEACHER_MARGIN = 0.05
_CN.DGIM.FINE_STUDY.TEACHER_BOOST = 0.5
_CN.DGIM.FINE_STUDY.TEACHER_SCHEDULE = [0.5, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0]
_CN.DGIM.FINE_STUDY.TRIPLET_WEIGHT = 0.03
_CN.DGIM.FINE_STUDY.TRIPLET_MARGIN = 0.15
_CN.DGIM.FINE_STUDY.SAMPLES = 128
_CN.DGIM.FINE_STUDY.RELATION_WEIGHT = 0.02
_CN.DGIM.FINE_STUDY.RELATION_TEMPERATURE = 0.2
_CN.DGIM.FINE_STUDY.GEO_WEIGHT = 0.05
_CN.DGIM.FINE_STUDY.GEO_DISTILL_WEIGHT = 0.02
_CN.DGIM.FINE_STUDY.GEO_NEIGHBORS = 10
_CN.DGIM.FINE_STUDY.GEO_NEGATIVE_LIMIT = 2.4
_CN.DGIM.FINE_STUDY.RANK_WEIGHT = 0.05
_CN.DGIM.FINE_STUDY.OFFSET_WEIGHT = 0.03
_CN.DGIM.FINE_STUDY.DYNAMIC_LR_SCALE = 0.2
_CN.DGIM.FINE_STUDY.CONFLICT_WEIGHT = 0.03
_CN.DGIM.FINE_STUDY.CONFLICT_MARGIN = 0.5
_CN.DGIM.FINE_STUDY.CROSS_TEMPERATURE = 0.07
_CN.DGIM.FINE_STUDY.TEACHER_SCALE = 1.0
_CN.DGIM.FINE_STUDY.PRECISION_WEIGHT = 0.1
_CN.DGIM.FINE_STUDY.COVERAGE_WEIGHT = 0.25
_CN.DGIM.FINE_STUDY.COVERAGE_TARGET = 0.95
_CN.DGIM.FINE_STUDY.GATE_TEMPERATURE = 0.02

# 5. DGIM Losses
# -- # coarse-level
_CN.DGIM.LOSS = CN()
_CN.DGIM.LOSS.COARSE_TYPE = 'focal'  # ['focal', 'cross_entropy']
_CN.DGIM.LOSS.COARSE_WEIGHT = 0.5  # default: 1.0

# -- # focal loss (coarse)
_CN.DGIM.LOSS.FOCAL_ALPHA = 0.25
_CN.DGIM.LOSS.FOCAL_GAMMA = 2.0
_CN.DGIM.LOSS.POS_WEIGHT = 1.0
_CN.DGIM.LOSS.NEG_WEIGHT = 1.0

# -- # fine-level
_CN.DGIM.LOSS.FINE_TYPE = 'l2_with_std'  # ['l2_with_std', 'l2']
_CN.DGIM.LOSS.FINE_WEIGHT = 0.3  # default: 1.0
_CN.DGIM.LOSS.FINE_CORRECT_THR = 1.0  # for filtering valid fine-level gts (some gt matches might fall out of the fine-level window)

# -- # sub-pixel
_CN.DGIM.LOSS.SUB_WEIGHT = 0.1  # default: 0.1

# Frozen DINOv3 targets are prepared offline; no teacher model is loaded by train.py.
_CN.TEACHER = CN()
_CN.TEACHER.ENABLED = True
_CN.TEACHER.MODE = 'pointwise_cosine'
_CN.TEACHER.START_EPOCH = 0
_CN.TEACHER.SHUFFLE = False
_CN.TEACHER.DIM = 384
_CN.TEACHER.WEIGHT = 0.05  # initial experiment setting, not a measured optimum
_CN.TEACHER.RAMP_EPOCHS = 5
_CN.TEACHER.STOP_EPOCH = 10  # zero-based epoch 10: no teacher loss or cache reads
_CN.TEACHER.PROTECT_FACTOR = 0.25  # multiply rank terms of designated low-recall/sham pairs
_CN.TEACHER.RESCUE_WEIGHT = 0.005  # peak coefficient for near-threshold positive rescue

##############  Dataset  ##############
_CN.DATASET = CN()
# 1. data config
# training and validating
_CN.DATASET.TRAINVAL_DATA_SOURCE = None  # options: ['ScanNet', 'MegaDepth']
_CN.DATASET.TRAIN_DATA_ROOT = None
_CN.DATASET.TRAIN_POSE_ROOT = None  # (optional directory for poses)
_CN.DATASET.TRAIN_NPZ_ROOT = None
_CN.DATASET.TRAIN_LIST_PATH = None
_CN.DATASET.TRAIN_INTRINSIC_PATH = None
_CN.DATASET.VAL_DATA_ROOT = None
_CN.DATASET.VAL_POSE_ROOT = None  # (optional directory for poses)
_CN.DATASET.VAL_NPZ_ROOT = None
_CN.DATASET.VAL_LIST_PATH = None    # None if val data from all scenes are bundled into a single npz file
_CN.DATASET.VAL_INTRINSIC_PATH = None
# testing
_CN.DATASET.TEST_DATA_SOURCE = None
_CN.DATASET.TEST_DATA_ROOT = None
_CN.DATASET.TEST_POSE_ROOT = None  # (optional directory for poses)
_CN.DATASET.TEST_NPZ_ROOT = None
_CN.DATASET.TEST_LIST_PATH = None   # None if test data from all scenes are bundled into a single npz file
_CN.DATASET.TEST_INTRINSIC_PATH = None

# 2. dataset config
# general options
_CN.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.4  # discard data with overlap_score < min_overlap_score
_CN.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0
_CN.DATASET.MGDPT_IMG_RESIZE = None
_CN.DATASET.MGDPT_IMG_PAD = True
_CN.DATASET.MGDPT_DF = 8
_CN.DATASET.PAIRED_AUGMENTATION = False
_CN.DATASET.PAIRED_WINDOW_SAMPLING = False
_CN.DATASET.EXPOSURE_PROBABILITY = 0.0  # chance of reducing exposure in one pretraining view

##############  Trainer  ##############
_CN.TRAINER = CN()
_CN.TRAINER.WORLD_SIZE = 1
_CN.TRAINER.STAGE = 'pretrain'
_CN.TRAINER.MAX_EPOCHS = 30
_CN.TRAINER.BATCH_SIZE = 3
_CN.TRAINER.NUM_WORKERS = 0
_CN.TRAINER.DEVICES = 1
_CN.TRAINER.NUM_NODES = 1
_CN.TRAINER.ACCELERATOR = 'gpu'
_CN.TRAINER.PRECISION = '32-true'
_CN.TRAINER.CUDA_MEMORY_FRACTION = 1.0  # share the allocator budget only for concurrent processes
_CN.TRAINER.CHECKPOINT_COARSE = False  # recompute coarse Transformer layers during backward
_CN.TRAINER.ACCUMULATE_GRAD_BATCHES = 1
_CN.TRAINER.EXP_NAME = None  # None selects repvit_dino, repvit, or repvgg from model settings
_CN.TRAINER.RUN_NAME = 'run01'
_CN.TRAINER.SAVE_EVERY_N_EPOCHS = 1
_CN.TRAINER.SAVE_LAST = True  # latest pointer; numbered snapshots are retained
_CN.TRAINER.LR = 5e-4
_CN.TRAINER.WARMUP_EPOCHS = 5
_CN.TRAINER.MILESTONES = [13, 17, 21, 23]
_CN.TRAINER.EARLY_STOP_ENABLED = False
_CN.TRAINER.EARLY_STOP_PATIENCE = 5
_CN.TRAINER.EARLY_STOP_MIN_DELTA = 1e-4

# optimizer
_CN.TRAINER.OPTIMIZER = "adamw"  # [adamw, cadamw, adam]
_CN.TRAINER.ADAM_DECAY = 0.  # ADAM: for adam
_CN.TRAINER.ADAMW_DECAY = 0.1
_CN.TRAINER.CADAMW_DECAY = 0.01

# Linear warmup and multistep decay use actual optimizer steps per epoch.
_CN.TRAINER.WARMUP_RATIO = 0.1
_CN.TRAINER.MSLR_GAMMA = 0.5

# gradient clipping
_CN.TRAINER.GRADIENT_CLIPPING = 0.5

# reproducibility
# Keep the same seed when resuming; each epoch derives its own data-loader seed.
_CN.TRAINER.SEED = 66


def get_cfg_defaults():
    """Get a yacs CfgNode object with default values for my_project."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    return _CN.clone()
