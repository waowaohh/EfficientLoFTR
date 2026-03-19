from copy import deepcopy
from pathlib import Path

import torch
import pytorch_lightning as pl
from loguru import logger

from src.loftr import LoFTR
from src.loftr.lora_utils import inject_lora_into_loftr, mark_only_lora_trainable
from src.losses.loftr_loss import LoFTRLoss
from src.loftr.utils.supervision import compute_supervision_coarse, compute_supervision_fine
from src.optimizers import build_scheduler
from src.utils.misc import lower_config
from src.utils.profiler import PassThroughProfiler


class PL_LoFTR_Dark3RLoRA(pl.LightningModule):
    """Dark3R-style teacher-student LoRA finetuning for EfficientLoFTR."""

    def __init__(
        self,
        config,
        pretrained_ckpt,
        lora_rank=8,
        lora_alpha=16.0,
        lora_dropout=0.0,
        lora_targets="coarse,fine,backbone_stage3",
        loss_lowlight_distill=1.0,
        loss_clean_keep=1.0,
        loss_task_lowlight=0.0,
        loss_task_clean=0.0,
        lowlight_gamma_min=1.8,
        lowlight_gamma_max=3.0,
        lowlight_scale_min=0.25,
        lowlight_scale_max=0.55,
        noise_std_min=0.01,
        noise_std_max=0.05,
        profiler=None,
    ):
        super().__init__()
        self.config = config
        _config = lower_config(self.config)
        self.loftr_cfg = lower_config(_config['loftr'])
        self.profiler = profiler or PassThroughProfiler()

        self.loss_lowlight_distill = loss_lowlight_distill
        self.loss_clean_keep = loss_clean_keep
        self.loss_task_lowlight = loss_task_lowlight
        self.loss_task_clean = loss_task_clean

        self.lowlight_gamma_min = lowlight_gamma_min
        self.lowlight_gamma_max = lowlight_gamma_max
        self.lowlight_scale_min = lowlight_scale_min
        self.lowlight_scale_max = lowlight_scale_max
        self.noise_std_min = noise_std_min
        self.noise_std_max = noise_std_max

        self.matcher = LoFTR(config=_config['loftr'], profiler=self.profiler)
        self.teacher_matcher = LoFTR(config=_config['loftr'], profiler=self.profiler)
        self.loss = LoFTRLoss(_config)

        if pretrained_ckpt:
            self._load_ckpt_to_matcher(self.matcher, pretrained_ckpt)
            self._load_ckpt_to_matcher(self.teacher_matcher, pretrained_ckpt)

        replace_stat = inject_lora_into_loftr(
            self.matcher,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            targets=lora_targets,
        )
        mark_only_lora_trainable(self.matcher)

        for p in self.teacher_matcher.parameters():
            p.requires_grad = False
        self.teacher_matcher.eval()

        trainable = sum(p.numel() for p in self.matcher.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.matcher.parameters())
        logger.info(f"LoRA targets: {lora_targets}")
        logger.info(f"LoRA replaced modules: {replace_stat}")
        logger.info(f"Student trainable params: {trainable/1e6:.2f}M / {total/1e6:.2f}M")

    def _load_ckpt_to_matcher(self, matcher, pretrained_ckpt):
        ckpt_path = Path(pretrained_ckpt)
        if ckpt_path.exists():
            ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)
            logger.info(f"[CKPT] Loading '{pretrained_ckpt}' ({ckpt_size_mb:.2f} MB)")
        state = torch.load(pretrained_ckpt, map_location='cpu')
        state_dict = state['state_dict'] if 'state_dict' in state else state
        msg = matcher.load_state_dict(state_dict, strict=False)
        missing = list(getattr(msg, 'missing_keys', []) or [])
        unexpected = list(getattr(msg, 'unexpected_keys', []) or [])
        logger.info(
            f"Load '{pretrained_ckpt}' | missing_keys={len(missing)}, unexpected_keys={len(unexpected)}"
        )

    def configure_optimizers(self):
        trainable_params = [p for p in self.matcher.parameters() if p.requires_grad]
        if self.config.TRAINER.OPTIMIZER.lower() == 'adam':
            optimizer = torch.optim.Adam(
                trainable_params,
                lr=self.config.TRAINER.TRUE_LR,
                weight_decay=self.config.TRAINER.ADAM_DECAY,
            )
        else:
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=self.config.TRAINER.TRUE_LR,
                weight_decay=self.config.TRAINER.ADAMW_DECAY,
            )
        scheduler = build_scheduler(self.config, optimizer)
        return [optimizer], [scheduler]

    def optimizer_step(
        self,
        epoch,
        batch_idx,
        optimizer,
        optimizer_idx,
        optimizer_closure,
        on_tpu,
        using_native_amp,
        using_lbfgs,
    ):
        warmup_step = self.config.TRAINER.WARMUP_STEP
        if self.trainer.global_step < warmup_step:
            if self.config.TRAINER.WARMUP_TYPE == 'linear':
                base_lr = self.config.TRAINER.WARMUP_RATIO * self.config.TRAINER.TRUE_LR
                lr = base_lr + (self.trainer.global_step / warmup_step) * abs(self.config.TRAINER.TRUE_LR - base_lr)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
            elif self.config.TRAINER.WARMUP_TYPE != 'constant':
                raise ValueError(f"Unknown lr warm-up strategy: {self.config.TRAINER.WARMUP_TYPE}")

        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()

    def _clone_batch(self, batch):
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                out[k] = v.clone()
            elif isinstance(v, list):
                out[k] = list(v)
            elif isinstance(v, tuple):
                out[k] = tuple(v)
            elif isinstance(v, dict):
                out[k] = deepcopy(v)
            else:
                out[k] = v
        return out

    def _apply_lowlight_noise(self, img):
        b = img.shape[0]
        device = img.device
        dtype = img.dtype

        gamma = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(self.lowlight_gamma_min, self.lowlight_gamma_max)
        scale = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(self.lowlight_scale_min, self.lowlight_scale_max)
        noise_std = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(self.noise_std_min, self.noise_std_max)

        x = img.clamp(0.0, 1.0)
        x = torch.pow(x + 1e-6, gamma) * scale
        x = x + torch.randn_like(x) * noise_std
        return x.clamp(0.0, 1.0)

    def _forward_teacher_clean(self, batch):
        with torch.no_grad():
            with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
                self.teacher_matcher(batch)

    def _forward_student_with_supervision(self, batch):
        with torch.autocast(enabled=False, device_type='cuda'):
            compute_supervision_coarse(batch, self.config)
        with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
            self.matcher(batch)
        with torch.autocast(enabled=False, device_type='cuda'):
            compute_supervision_fine(batch, self.config, self.logger)
        with torch.autocast(enabled=self.config.LOFTR.MP, device_type='cuda'):
            self.loss(batch)

    @staticmethod
    def _safe_mse(a, b):
        if a is None or b is None:
            return None
        if not torch.is_tensor(a) or not torch.is_tensor(b):
            return None
        if a.numel() == 0 or b.numel() == 0:
            return None
        return torch.mean((a - b.detach()) ** 2)

    def _distill_terms(self, teacher_batch, student_batch):
        loss_terms = []
        coarse = self._safe_mse(student_batch.get('conf_matrix'), teacher_batch.get('conf_matrix'))
        if coarse is not None:
            loss_terms.append(coarse)

        fine = self._safe_mse(student_batch.get('conf_matrix_f'), teacher_batch.get('conf_matrix_f'))
        if fine is not None:
            loss_terms.append(fine)

        expec = self._safe_mse(student_batch.get('expec_f'), teacher_batch.get('expec_f'))
        if expec is not None:
            loss_terms.append(expec)

        if not loss_terms:
            return torch.tensor(0.0, device=student_batch['image0'].device)
        return sum(loss_terms)

    def training_step(self, batch, batch_idx):
        # 1) teacher on clean images (frozen standard)
        teacher_clean_batch = self._clone_batch(batch)
        self._forward_teacher_clean(teacher_clean_batch)

        # 2) student on lowlight+noise images
        student_low_batch = self._clone_batch(batch)
        student_low_batch['image0'] = self._apply_lowlight_noise(student_low_batch['image0'])
        student_low_batch['image1'] = self._apply_lowlight_noise(student_low_batch['image1'])
        self._forward_student_with_supervision(student_low_batch)

        # 3) student on clean images (capability retention)
        student_clean_batch = self._clone_batch(batch)
        self._forward_student_with_supervision(student_clean_batch)

        # distillation losses
        loss_distill_low = self._distill_terms(teacher_clean_batch, student_low_batch)
        loss_clean_keep = self._distill_terms(teacher_clean_batch, student_clean_batch)

        # optional supervised LoFTR losses from student branches
        task_low = student_low_batch.get('loss', torch.tensor(0.0, device=loss_distill_low.device))
        task_clean = student_clean_batch.get('loss', torch.tensor(0.0, device=loss_distill_low.device))

        total_loss = (
            self.loss_lowlight_distill * loss_distill_low
            + self.loss_clean_keep * loss_clean_keep
            + self.loss_task_lowlight * task_low
            + self.loss_task_clean * task_clean
        )

        if self.trainer.global_rank == 0 and self.global_step % self.trainer.log_every_n_steps == 0:
            self.log('train/loss_total', total_loss, prog_bar=True, on_step=True, on_epoch=False, rank_zero_only=True)
            self.log('train/loss_lowlight_distill', loss_distill_low, on_step=True, on_epoch=False, rank_zero_only=True)
            self.log('train/loss_clean_keep', loss_clean_keep, on_step=True, on_epoch=False, rank_zero_only=True)
            self.log('train/loss_task_lowlight', task_low, on_step=True, on_epoch=False, rank_zero_only=True)
            self.log('train/loss_task_clean', task_clean, on_step=True, on_epoch=False, rank_zero_only=True)

        return {'loss': total_loss}
