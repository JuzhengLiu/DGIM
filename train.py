"""Run one manually selected DGIM training stage; never starts another stage."""

import argparse
import os
from pathlib import Path
import subprocess

from loguru import logger
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

from src.config.training import prepare_training
from src.dgim.backbone import BACKBONE_NAMES
from src.lightning.checkpoint import StageCheckpoint, StopAfterEpoch
from src.lightning.data import MultiSceneDataModule
from src.lightning.lightning_dgim import PL_DGIM
from src.utils.reproducibility import configure_determinism


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('pretrain', 'finetune'), required=True)
    parser.add_argument('--config', dest='stage_config', default=None,
                        help='stage YML; defaults to paths.pretrain_config or paths.finetune_config')
    parser.add_argument('--paths', dest='paths_config', default=None, help='resource path YML override')
    parser.add_argument('--model-config', '--main_cfg_path', dest='main_cfg_path', default=None)
    parser.add_argument('--data-config', '--data_cfg_path', dest='data_cfg_path', default=None)
    parser.add_argument('--backbone', type=str.lower, choices=tuple(BACKBONE_NAMES), default=None)
    parser.add_argument('--no-teacher', action='store_true')
    parser.add_argument('--exp-name', '--exp_name', dest='exp_name', default=None)
    parser.add_argument('--run-name', default=None, help='new experiment directory, e.g. run02')
    parser.add_argument('--batch-size', '--batch_size', dest='batch_size', type=int, default=None)
    parser.add_argument('--seed', type=int, help='master seed for sampling, augmentation and model initialization')
    parser.add_argument('--num-workers', '--num_workers', dest='num_workers', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--stop-after-epoch', type=int, metavar='N',
                        help='finish this invocation after epoch N (1-based); retain the full stage schedule')
    parser.add_argument('--devices', type=int, default=None)
    parser.add_argument('--num-nodes', type=int, default=None)
    parser.add_argument('--accelerator', choices=('gpu', 'cpu', 'auto'), default=None)
    parser.add_argument('--precision', choices=('32-true', '16-mixed', 'bf16-mixed'), default=None)
    parser.add_argument('--gpu-headroom-gb', type=float,
                        help='single GPU: leave this many decimal GB for other work')
    parser.add_argument('--board-limit-gb', type=float,
                        help='single physical GPU: decimal GB budget including other board users')
    parser.add_argument('--accumulate-grad-batches', type=int, default=None)
    parser.add_argument('--save-every-n-epochs', type=int, default=None)
    parser.add_argument('--pretrained', '--ckpt_path', dest='pretrained', default=None,
                        help="initialize matcher only; overrides this stage's init checkpoint path")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument('--resume', '--resume_from_checkpoint', dest='resume', default=None,
                        help="resume the same stage, writing back to this checkpoint's directory")
    resume.add_argument('--fresh', action='store_true',
                        help='start a new run even when a resume checkpoint is set in the paths YML')
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument('--disable-checkpoint', '--disable_ckpt', dest='disable_ckpt', action='store_true')
    checkpoints.add_argument('--write-checkpoint-path', type=Path, metavar='FILE',
                             help='after training, write the final checkpoint path to FILE')
    return parser.parse_args()


def main():
    args = parse_args()
    configure_determinism()
    config, paths = prepare_training(args)
    fraction = config.TRAINER.CUDA_MEMORY_FRACTION
    if args.gpu_headroom_gb is not None or args.board_limit_gb is not None:
        if args.accelerator != 'gpu' or args.devices != 1 or (args.gpu_headroom_gb is not None and args.gpu_headroom_gb <= 0):
            raise ValueError('--gpu-headroom-gb requires a positive reserve and one GPU.')
        free, _ = torch.cuda.mem_get_info(0)
        total = torch.cuda.get_device_properties(0).total_memory
        # Contexts and library workspaces can allocate outside PyTorch's allocator.
        limit = free - ((args.gpu_headroom_gb or 0) + 1.0) * 1e9
        if args.board_limit_gb is not None:
            physical = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
            used_mib = int(subprocess.check_output(
                ['nvidia-smi', '-i', physical, '--query-gpu=memory.used',
                 '--format=csv,noheader,nounits'], text=True).strip())
            board_budget = args.board_limit_gb * 1e9 - used_mib * 2**20
            limit = min(limit, board_budget + torch.cuda.memory_reserved(0) - 0.8e9)
        if limit <= 0:
            raise RuntimeError('Insufficient GPU memory for the configured free-space reserve.')
        fraction = min(limit / total, fraction)
        logger.info('CUDA allocator limit {:.2f} GB, requested headroom {} GB, board limit {} GB',
                    limit / 1e9, args.gpu_headroom_gb, args.board_limit_gb)
    if fraction < 1.0 and args.accelerator == 'gpu':
        # A lone worker must not cache a cuDNN convolution plan that needs its peer's memory.
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        logger.info('CUDA allocator share per training process: {:.0%}', fraction)
    pl.seed_everything(config.TRAINER.SEED, workers=True)
    model = PL_DGIM(config, pretrained_ckpt=args.pretrained_checkpoint)
    data_module = MultiSceneDataModule(args, config)
    tensorboard = TensorBoardLogger(
        save_dir=paths['log_dir'], name=f'{args.exp_name}/{args.stage}/{args.run_name}',
        default_hp_metric=False,
    )
    callbacks = [LearningRateMonitor(logging_interval='step')]
    if args.stop_after_epoch is not None:
        if not 1 <= args.stop_after_epoch <= args.epochs:
            raise ValueError('--stop-after-epoch must be within the configured stage.')
        if args.devices * args.num_nodes != 1 or args.disable_ckpt:
            raise ValueError('Epoch hand-over requires one device and checkpoint saving.')
    if args.devices * args.num_nodes == 1 and not args.disable_ckpt:
        callbacks.append(StopAfterEpoch(args.stop_after_epoch))
    if config.TRAINER.EARLY_STOP_ENABLED:
        callbacks.append(EarlyStopping(
            monitor='train/epoch_loss_match', mode='min',
            patience=config.TRAINER.EARLY_STOP_PATIENCE,
            min_delta=config.TRAINER.EARLY_STOP_MIN_DELTA,
            check_on_train_epoch_end=True,
        ))
    if not args.disable_ckpt:
        callbacks.append(StageCheckpoint(
            dirpath=args.checkpoint_dir,
            every_n_epochs=config.TRAINER.SAVE_EVERY_N_EPOCHS,
            save_last=config.TRAINER.SAVE_LAST,
        ))
    distributed = args.devices * args.num_nodes > 1
    strategy = DDPStrategy(find_unused_parameters=True) if distributed else 'auto'
    trainer = pl.Trainer(
        accelerator=args.accelerator, devices=args.devices, num_nodes=args.num_nodes,
        precision=args.precision, strategy=strategy, max_epochs=args.epochs,
        deterministic=True, benchmark=False,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=config.TRAINER.GRADIENT_CLIPPING,
        callbacks=callbacks, logger=tensorboard, default_root_dir=paths['log_dir'],
        enable_checkpointing=not args.disable_ckpt, use_distributed_sampler=True,
        reload_dataloaders_every_n_epochs=1,
        sync_batchnorm=distributed and args.accelerator in ('auto', 'gpu') and torch.cuda.is_available(),
        num_sanity_val_steps=0, log_every_n_steps=50,
    )
    logger.info(
        'Stage={} | init={} | resume={} | checkpoints={} | save every {} epochs',
        args.stage, args.pretrained_checkpoint, args.resume_checkpoint,
        args.checkpoint_dir, config.TRAINER.SAVE_EVERY_N_EPOCHS,
    )
    trainer.fit(model, datamodule=data_module, ckpt_path=args.resume_checkpoint)
    device = trainer.strategy.root_device
    if device.type == 'cuda':
        logger.info(
            'Stage={} rank={} CUDA peak allocated={:.3f} GB, reserved={:.3f} GB',
            args.stage, trainer.global_rank, torch.cuda.max_memory_allocated(device) / 1e9,
            torch.cuda.max_memory_reserved(device) / 1e9,
        )
    if args.write_checkpoint_path is not None and trainer.is_global_zero:
        if trainer.interrupted:
            raise SystemExit(130)
        checkpoint = trainer.checkpoint_callback
        # Without a rolling last.ckpt the final epoch archive is the latest save.
        final_path = Path(checkpoint.last_model_path or checkpoint.best_model_path).resolve(strict=True)
        if not final_path.is_file():
            raise FileNotFoundError(f'No checkpoint saved for {args.stage} in {args.checkpoint_dir}')
        args.write_checkpoint_path.write_text(str(final_path) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
