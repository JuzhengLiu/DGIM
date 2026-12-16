"""Training-only DataModule with an explicit pretrain/finetune lifecycle."""

from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
import yaml

from src.config.paths import load_paths
from src.config.fine_study import FINE_TEACHERS, fine_teacher_strength
from src.datasets.multi_modality import MultiModality


def epoch_loader(dataset, batch_size, workers, pin_memory, seed, epoch, *, paired=False):
    generator = torch.Generator().manual_seed(seed + epoch)
    sampler = None
    if paired:
        # Freeze the first legacy shuffle for this epoch. DataLoader normally
        # draws a worker base seed before RandomSampler draws its permutation.
        # Lightning may construct a second iterator when restoring an epoch;
        # that must not silently advance the training-pair permutation.
        sampler_rng = torch.Generator().manual_seed(seed + epoch)
        torch.empty((), dtype=torch.int64).random_(generator=sampler_rng)
        sampler = torch.randperm(len(dataset), generator=sampler_rng).tolist()
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                      pin_memory=pin_memory, shuffle=sampler is None, sampler=sampler,
                      persistent_workers=False, generator=generator)


class MultiSceneDataModule(pl.LightningDataModule):
    def __init__(self, args, config):
        super().__init__()
        self.config = config
        self.project_paths = getattr(args, "project_paths", None)
        if self.project_paths is None:
            self.project_paths = load_paths(getattr(args, "paths_config", None))
        self.stage = config.TRAINER.STAGE
        self.fine_study = config.DGIM.FINE_STUDY if self.stage == "finetune" else {}
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.pin_memory = getattr(args, "pin_memory", True)
        self.seed = config.TRAINER.SEED
        self.teacher_enabled = (
            self.stage == "pretrain" and config.TEACHER.ENABLED and config.TEACHER.WEIGHT > 0
            and config.TEACHER.MODE != "decision_rank_student"
        )
        self.teacher_start_epoch = config.TEACHER.START_EPOCH
        self.teacher_stop_epoch = config.TEACHER.STOP_EPOCH
        self.train_dataset = None
        if self.stage == "finetune" and self.num_workers != 0:
            raise ValueError("Finetuning keeps the frozen style generator in the training process; --num-workers must be 0.")

    def setup(self, stage=None):
        if stage not in (None, "fit"):
            raise ValueError("This DataModule implements training only (stage='fit').")
        if self.train_dataset is not None:
            return
        # Do not open teacher caches during setup: the restored epoch is not
        # necessarily available yet. train_dataloader enables them when needed.
        self.train_dataset = MultiModality(
            self.project_paths["train_data_root"],
            mode="train",
            img_resize=self.config.DATASET.MGDPT_IMG_RESIZE,
            df=self.config.DATASET.MGDPT_DF,
            img_padding=self.config.DATASET.MGDPT_IMG_PAD,
            style_dir=self.project_paths["style_dir"],
            style_checkpoint=self.project_paths["style_checkpoint"],
            style_device=self.trainer.strategy.root_device,
            coarse_scale=1 / self.config.DGIM.RESOLUTION[0],
            training_stage=self.stage,
            teacher_cache_dir=self.project_paths.get("teacher_cache_dir"),
            teacher_enabled=False,
            fine_teacher=self.fine_study.get("MODE") in FINE_TEACHERS,
            fine_mode=self.fine_study.get("MODE", ""),
            paired_seed=self.seed if self.config.DATASET.PAIRED_AUGMENTATION else None,
            exposure_probability=self.config.DATASET.EXPOSURE_PROBABILITY,
        )
        manifest = self.project_paths.get("train_pairs_manifest")
        if manifest:
            with Path(manifest).open(encoding="utf-8") as stream:
                target_ids = yaml.safe_load(stream)["targets"]
            root = Path(self.project_paths["train_data_root"])
            pairs = {Path(pair["image1_path"]).relative_to(root).as_posix(): pair
                     for pair in self.train_dataset.dataset}
            self.train_dataset.dataset = [pairs[target] for target in target_ids]

    def train_dataloader(self):
        if self.train_dataset is None:
            raise RuntimeError("The training dataset has not been set up.")
        epoch = max(
            self.trainer.current_epoch,
            getattr(self.trainer.lightning_module, "resume_data_epoch", 0),
        )
        self.train_dataset.set_teacher_enabled(
            (self.teacher_enabled and self.teacher_start_epoch <= epoch < self.teacher_stop_epoch)
            or fine_teacher_strength(self.fine_study, epoch) > 0
        )
        self.train_dataset.epoch = epoch
        return epoch_loader(self.train_dataset, self.batch_size, self.num_workers,
                            self.pin_memory, self.seed, epoch,
                            paired=self.config.DATASET.PAIRED_WINDOW_SAMPLING)
