"""DGIM training on Lightning 2.x with optional cached feature supervision."""

from collections.abc import Mapping
import hashlib

from loguru import logger
import pytorch_lightning as pl
from pytorch_lightning.profilers import PassThroughProfiler
import torch
from torch import nn

from src.dgim import DGIM
from src.config.fine_study import FINE_TEACHERS, P20_STUDIES, fine_teacher_strength
from src.losses.lsnet_fine import fine_auxiliary
from src.dgim.utils.supervision import compute_supervision_coarse, compute_supervision_fine
from src.losses.dgim_loss import DGIMLoss
from src.losses.decision_guidance import DECISION_MODES, prepare_positive_guidance
from src.losses.teacher_loss import TEACHER_MODES, distillation_loss, teacher_weight
from src.optimizers import build_optimizer, build_scheduler, optimizer_steps_per_epoch
from src.utils.reproducibility import pair_order_digest, runtime_signature


def config_to_dict(value, lowercase=False):
    """Save configuration metadata as plain dictionaries, without YACS objects."""
    if isinstance(value, Mapping):
        return {
            str(key).lower() if lowercase else key: config_to_dict(item, lowercase)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [config_to_dict(item, lowercase) for item in value]
    return value


class PL_DGIM(pl.LightningModule):
    def __init__(self, config, pretrained_ckpt=None, profiler=None, dump_dir=None):
        super().__init__()
        self.config = config
        self.training_config = config_to_dict(config)
        lower_config = config_to_dict(config, lowercase=True)
        self.dgim_cfg = lower_config["dgim"]
        self.fine_study = self.dgim_cfg.get("fine_study", {})
        self.fine_mode = self.fine_study.get("mode", "")
        self.profiler = profiler or PassThroughProfiler()
        self.matcher = DGIM(config=self.dgim_cfg)
        self.matcher.dgim_coarse.checkpoint_layers = config.TRAINER.CHECKPOINT_COARSE
        self.loss = DGIMLoss(lower_config)
        self.dump_dir = dump_dir
        self.initialization_checkpoint = pretrained_ckpt
        self.teacher_enabled = (
            config.TRAINER.STAGE == "pretrain"
            and config.TEACHER.ENABLED
            and config.TEACHER.WEIGHT > 0
        )
        # Only pretraining with a teacher has projection parameters. It maps
        # the student's raw /8 features to the fixed cached teacher dimension.
        self.teacher_projection = None
        self.decision_mode = config.TEACHER.MODE if config.TEACHER.MODE in DECISION_MODES else None
        if self.teacher_enabled and not self.decision_mode:
            if config.TEACHER.MODE not in TEACHER_MODES:
                raise ValueError(f"Unknown TEACHER.MODE {config.TEACHER.MODE}.")
            self.teacher_projection = nn.Conv2d(
                config.DGIM.COARSE.D_MODEL, config.TEACHER.DIM, kernel_size=1, bias=False
            )
            nn.init.kaiming_normal_(self.teacher_projection.weight, mode="fan_out", nonlinearity="linear")
        self._lr_scheduler = None
        self._resume_runtime = None
        self.resume_data_epoch = 0
        self._epoch_totals = None
        self._epoch_pair_ids = []
        if pretrained_ckpt:
            self._load_pretrained_matcher(pretrained_ckpt)

    def _load_pretrained_matcher(self, filename):
        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("state_dict"), Mapping):
            raise ValueError("--pretrained requires a Lightning checkpoint containing state_dict.")
        state = {
            name[len("matcher."):]: tensor
            for name, tensor in checkpoint["state_dict"].items()
            if name.startswith("matcher.")
        }
        if not state:
            raise ValueError("The pretrained checkpoint contains no matcher.* parameters.")
        saved_model = checkpoint.get("dgim_config")
        if saved_model is not None:
            source_backbone = saved_model.get("backbone_type")
            if source_backbone != self.dgim_cfg["backbone_type"]:
                raise ValueError(
                    f"Cannot initialize {self.dgim_cfg['backbone_type']} with a "
                    f"{source_backbone} matcher checkpoint."
                )
        # A3 contains all shared weights. Only the experimental branch starts
        # fresh, so strict loading still detects an incomplete parent.
        branch = {"L3": "fine_matching.quality_head.", "L5": "fine_preprocess.fusion_gate."}
        prefix = branch.get(self.fine_mode)
        if self.fine_mode in P20_STUDIES:
            prefix = ("fine_matching.geometry.", "fine_matching.refinement.", "fine_preprocess.affine.")
        if prefix and not any(key.startswith(prefix) for key in state):
            state.update({k: v for k, v in self.matcher.state_dict().items() if k.startswith(prefix)})
        try:
            self.matcher.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise ValueError(
                "The pretrained matcher architecture does not match this run. "
                "Use a checkpoint from the same backbone and block configuration; "
                "RepVGG weights cannot initialize the custom RepViT."
            ) from error
        logger.info("Loaded matcher parameters from {}; optimizer and teacher projection start fresh.", filename)

    def configure_optimizers(self):
        optimizer = build_optimizer(self, self.config)
        scheduler_config = build_scheduler(self.config, optimizer)
        self._lr_scheduler = scheduler_config["scheduler"]
        return {"optimizer": optimizer, "lr_scheduler": scheduler_config}

    def _runtime_metadata(self):
        return {
            "batch_size": self.trainer.datamodule.batch_size,
            "world_size": self.trainer.world_size,
            "accumulate_grad_batches": self.trainer.accumulate_grad_batches,
            "num_training_batches": int(self.trainer.num_training_batches),
            "steps_per_epoch": self._lr_scheduler.steps_per_epoch,
        }

    def on_train_start(self):
        steps = optimizer_steps_per_epoch(
            self.trainer.num_training_batches, self.trainer.accumulate_grad_batches
        )
        self._lr_scheduler.configure_steps_per_epoch(steps)
        if self._resume_runtime is not None:
            current = self._runtime_metadata()
            for key in ("batch_size", "world_size", "accumulate_grad_batches",
                        "num_training_batches", "steps_per_epoch"):
                if self._resume_runtime.get(key) != current[key]:
                    raise ValueError(
                        f"--resume requires unchanged {key}: "
                        f"{self._resume_runtime.get(key)} != {current[key]}. "
                        "Use --pretrained to start a new schedule."
                    )
        logger.info(
            "Stage={} | optimizer={} | optimizer steps/epoch={} | teacher={} | LR={}",
            self.config.TRAINER.STAGE, type(self._lr_scheduler.optimizer).__name__,
            steps, self.teacher_enabled,
            self._lr_scheduler.get_last_lr()[0],
        )

    def on_save_checkpoint(self, checkpoint):
        checkpoint["dgim_config"] = config_to_dict(self.dgim_cfg)
        checkpoint["numerical_environment"] = runtime_signature(self.device)
        checkpoint["training_config"] = config_to_dict(self.training_config)
        checkpoint["training_runtime"] = self._runtime_metadata()
        checkpoint_callback = self.trainer.checkpoint_callback
        checkpoint["training_run"] = {
            "stage": self.config.TRAINER.STAGE,
            "run_name": self.config.TRAINER.RUN_NAME,
            "initialization_checkpoint": self.initialization_checkpoint,
            "checkpoint_dir": (
                str(checkpoint_callback.dirpath) if checkpoint_callback is not None else None
            ),
            "log_dir": self.trainer.log_dir,
        }
        if self._epoch_pair_ids:
            order = torch.cat(self._epoch_pair_ids)
            checkpoint["training_run"].update(pair_order_sha256=pair_order_digest(order), pair_count=order.numel())

    def on_load_checkpoint(self, checkpoint):
        self.initialization_checkpoint = checkpoint.get("training_run", {}).get("initialization_checkpoint")
        saved = checkpoint.get("training_config")
        if not isinstance(saved, Mapping):
            raise ValueError(
                "This checkpoint has no training metadata for a safe Lightning 2 resume. "
                "Use --pretrained to load its matcher and start a new run."
            )
        saved_trainer = saved.get("TRAINER", {})
        if "LR" not in saved_trainer:
            raise ValueError(
                "This checkpoint uses the v4 training schedule. Load its matcher with "
                "--pretrained in a new run. Full resume requires training metadata from v5 or later."
            )
        for section in ("DGIM", "TEACHER"):
            settings = saved.get(section, {})
            if section == "TEACHER":
                # Before the mode field was introduced every run used pointwise cosine.
                settings = {"MODE": "pointwise_cosine", "START_EPOCH": 0, "SHUFFLE": False,
                            "PROTECT_FACTOR": 0.25, "RESCUE_WEIGHT": 0.005, **settings}
            if section == "DGIM":
                settings = {"SHARED_HEAD_SEED": -1, **settings}
                # Checkpoints predating the ablation trained the subpixel MLP.
                settings["FINE"] = {"NO_GRAD_MATCH": False, **settings.get("FINE", {})}
                if "FINE_STUDY" not in settings and not self.training_config[section].get("FINE_STUDY", {}).get("MODE"):
                    if "FINE_STUDY" in self.training_config[section]:
                        settings["FINE_STUDY"] = self.training_config[section]["FINE_STUDY"]
                # Older studies never read the P20-specific settings.
                if "FINE_STUDY" in settings:
                    settings["FINE_STUDY"].setdefault("GEO_NEGATIVE_LIMIT", 2.4)
                if "FINE_STUDY" in settings and settings["FINE_STUDY"].get("MODE") not in P20_STUDIES:
                    settings["FINE_STUDY"] = {**self.training_config[section].get("FINE_STUDY", {}),
                                              **settings["FINE_STUDY"]}
            if settings != self.training_config[section]:
                raise ValueError(f"--resume requires the same {section} configuration as the checkpoint.")
        # Maximum epochs may be extended. Stage, optimization, and distillation
        # settings must remain unchanged to preserve the resumed schedule.
        trainer_keys = (
            "STAGE", "LR", "ADAM_DECAY",
            "ADAMW_DECAY", "WARMUP_EPOCHS", "WARMUP_RATIO",
            "MILESTONES", "MSLR_GAMMA",
            "GRADIENT_CLIPPING", "SEED",
        )
        optimizer_name = self.training_config["TRAINER"]["OPTIMIZER"].lower()
        if saved_trainer["OPTIMIZER"].lower() != optimizer_name:
            raise ValueError("--resume requires unchanged TRAINER.OPTIMIZER.")
        if optimizer_name == "cadamw":
            trainer_keys += ("CADAMW_DECAY",)
        for key in trainer_keys:
            if saved_trainer.get(key) != self.training_config["TRAINER"][key]:
                raise ValueError(f"--resume requires unchanged TRAINER.{key}.")
        for key in ("MGDPT_IMG_RESIZE", "MGDPT_IMG_PAD", "MGDPT_DF"):
            if saved.get("DATASET", {}).get(key) != self.training_config["DATASET"][key]:
                raise ValueError(f"--resume requires unchanged DATASET.{key}.")
        for key, default in (("PAIRED_AUGMENTATION", False), ("EXPOSURE_PROBABILITY", 0.0),
                             ("PAIRED_WINDOW_SAMPLING", False)):
            if saved.get("DATASET", {}).get(key, default) != self.training_config["DATASET"][key]:
                raise ValueError(f"--resume requires unchanged DATASET.{key}.")
        self._resume_runtime = checkpoint.get("training_runtime")
        if not isinstance(self._resume_runtime, Mapping):
            raise ValueError("--resume requires training_runtime metadata from this training entry point.")
        # Lightning 2.2 creates the first loader before on_run_start updates
        # current_epoch after an epoch-end restore. At that save boundary,
        # processed already counts the finished epoch but completed does not.
        progress = (checkpoint.get("loops", {}).get("fit_loop", {})
                    .get("epoch_progress", {}).get("current", {}))
        processed = progress.get("processed")
        if (isinstance(processed, int) and processed >= 0
                and progress.get("ready") == processed
                and progress.get("started") == processed):
            self.resume_data_epoch = processed

    def _teacher_weight(self):
        return teacher_weight(
            self.current_epoch,
            enabled=self.teacher_enabled,
            weight=self.config.TEACHER.WEIGHT,
            ramp_epochs=self.config.TEACHER.RAMP_EPOCHS,
            stop_epoch=self.config.TEACHER.STOP_EPOCH,
            start_epoch=self.config.TEACHER.START_EPOCH,
        )

    def _trainval_inference(self, batch, return_backbone=False):
        device_type = batch["image0"].device.type
        with self.profiler.profile("Compute coarse supervision"):
            with torch.autocast(device_type=device_type, enabled=False):
                compute_supervision_coarse(batch, self.config)
        if batch.get("guide_mode") in ("decision_focal", "decision_windows"):
            prepare_positive_guidance(batch, batch["guide_mode"], batch["guide_weight"],
                                      batch["guide_shuffle"], batch["guide_generator"])
        with self.profiler.profile("DGIM"):
            self.matcher(batch, return_backbone=return_backbone)
        with self.profiler.profile("Compute fine supervision"):
            with torch.autocast(device_type=device_type, enabled=False):
                compute_supervision_fine(batch, self.config)
        with self.profiler.profile("Compute matching losses"):
            self.loss(batch)

    def on_train_epoch_start(self):
        # Keep only detached sums, rather than an epoch of output/graph tensors.
        self._epoch_totals = torch.zeros(7, device=self.device, dtype=torch.float64)
        self._epoch_pair_ids = []

    def training_step(self, batch, batch_idx):
        if self.config.DATASET.PAIRED_WINDOW_SAMPLING:
            batch["window_sampling_seed"] = self.config.TRAINER.SEED + self.current_epoch * 1000003 + batch_idx
            self._epoch_pair_ids.append(batch["pair_id"].detach().reshape(-1))
        if self.config.DATASET.PAIRED_AUGMENTATION and batch_idx == 0:
            digest = hashlib.sha256()
            for key in ("pair_id", "image0", "image1"):
                digest.update(batch[key].detach().contiguous().cpu().numpy().tobytes())
            logger.info("Epoch {} first batch pairs and student pixels SHA256 {}",
                        self.current_epoch + 1, digest.hexdigest())
        weight = self._teacher_weight()
        if self.decision_mode and weight > 0:
            generator = torch.Generator(device=batch["image0"].device)
            generator.manual_seed(self.config.TRAINER.SEED + self.current_epoch * 1000003 + batch_idx)
            batch.update(guide_mode=self.decision_mode, guide_weight=weight,
                         guide_shuffle=self.config.TEACHER.SHUFFLE, guide_generator=generator,
                         guide_protect_factor=self.config.TEACHER.PROTECT_FACTOR)
        strength = fine_teacher_strength(self.config.DGIM.FINE_STUDY, self.current_epoch) if self.fine_mode else 0.
        if self.fine_mode in P20_STUDIES:
            batch["fine_strength"] = strength
        self._trainval_inference(batch, return_backbone=weight > 0 and self.decision_mode is None)
        matching_loss = batch["loss"]
        feature_loss = matching_loss.new_zeros(())
        if weight > 0 and self.decision_mode is None:
            feature_loss = distillation_loss(self.config.TEACHER.MODE, self.teacher_projection, batch)
        elif "decision_rank_loss" in batch:
            feature_loss = batch["decision_rank_loss"]
        total_loss = matching_loss + weight * feature_loss
        if self.fine_mode in P20_STUDIES:
            feature_loss = strength * self.fine_study["teacher_scale"] * batch.get("study_teacher", feature_loss)
            aux = batch.get("study_aux", 0.) + feature_loss
            total_loss = matching_loss + aux
            batch.setdefault("guide_stats", {}).update(fine_aux=aux.detach(),
                                                       fine_strength=aux.new_tensor(strength))
        elif self.fine_mode in ("L2", "L3", *FINE_TEACHERS):
            stats = batch.setdefault("guide_stats", {})
            if self.fine_mode == "L3":
                aux = self.fine_study["quality_weight"] * batch["quality_loss"]
            else:
                aux, extra = fine_auxiliary(batch, self.fine_study, strength)
                stats.update(extra)
            total_loss = matching_loss + aux
            stats["fine_aux"] = aux.detach()
            stats["fine_strength"] = aux.new_tensor(strength)
            # Keep the original matching terms, auxiliary contribution, and
            # teacher's contribution distinguishable for the L2/L6 comparison.
            if self.fine_mode in FINE_TEACHERS:
                feature_loss = stats.get("teacher_delta", aux.detach())
        if "decision_rescue_loss" in batch:
            rescue = batch["decision_rescue_loss"]
            coefficient = self.config.TEACHER.RESCUE_WEIGHT * weight / self.config.TEACHER.WEIGHT
            total_loss = total_loss + coefficient * rescue
            batch["guide_stats"]["rescue_loss"] = rescue.detach()
        if "exposure_applied" in batch:
            batch.setdefault("guide_stats", {})["exposure_fraction"] = batch["exposure_applied"].float().mean()
        batch_size = batch["image0"].shape[0]
        metrics = {
            "loss": total_loss,
            "loss_match": matching_loss,
            "loss_c": batch["loss_c"],
            "loss_f": batch["loss_f"],
            "loss_sub": batch["loss_sub"],
            "loss_teacher": feature_loss,
        }
        self.log_dict(
            {f"train/{name}": value.detach() for name, value in metrics.items()},
            on_step=True, on_epoch=False, batch_size=batch_size, sync_dist=False,
        )
        logged_weight = strength if self.fine_mode in FINE_TEACHERS else weight
        self.log("train/teacher_weight", logged_weight, on_step=True, on_epoch=False,
                 batch_size=batch_size)
        if batch.get("guide_stats"):
            self.log_dict({f"guide/{key}": value.detach() for key, value in batch["guide_stats"].items()},
                          on_step=False, on_epoch=True, batch_size=batch_size, sync_dist=False)
        values = torch.stack([value.detach().double() for value in metrics.values()])
        self._epoch_totals[:6] += values * batch_size
        self._epoch_totals[6] += batch_size
        return total_loss

    def on_train_epoch_end(self):
        # Reduce sums and sample counts, so DDP logs the true weighted mean.
        totals = self.trainer.strategy.reduce(self._epoch_totals, reduce_op="sum")
        means = totals[:6] / totals[6].clamp_min(1)
        names = ("loss", "loss_match", "loss_c", "loss_f", "loss_sub", "loss_teacher")
        self.log_dict(
            {f"train/epoch_{name}": value for name, value in zip(names, means)},
            on_step=False, on_epoch=True, sync_dist=False, batch_size=1,
        )
        self._epoch_totals = None
