import math
import argparse
from distutils.util import strtobool
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from loguru import logger as loguru_logger

from src.config.default import get_cfg_defaults
from src.utils.misc import get_rank_zero_only_logger, setup_gpus
from src.utils.profiler import build_profiler
from src.lightning.data import MultiSceneDataModule
from src.lightning.lightning_loftr_dark3r_lora import PL_LoFTR_Dark3RLoRA

loguru_logger = get_rank_zero_only_logger(loguru_logger)


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('data_cfg_path', type=str, help='data config path')
    parser.add_argument('main_cfg_path', type=str, help='main config path')
    parser.add_argument('--exp_name', type=str, default='dark3r_lora')
    parser.add_argument('--batch_size', type=int, default=4, help='batch_size per gpu')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pin_memory', type=lambda x: bool(strtobool(x)), nargs='?', default=True)
    parser.add_argument('--ckpt_path', type=str, required=True, help='path to pretrained EfficientLoFTR ckpt')
    parser.add_argument('--disable_ckpt', action='store_true', help='disable checkpoint saving')
    parser.add_argument('--profiler_name', type=str, default=None, help='options: [inference, pytorch]')
    parser.add_argument('--disable_mp', action='store_true', help='disable mixed-precision training')

    # Stable default: moderate LoRA capacity with slight regularization.
    parser.add_argument('--lora_rank', type=int, default=4)
    parser.add_argument('--lora_alpha', type=float, default=8.0)
    parser.add_argument('--lora_dropout', type=float, default=0.05)
    parser.add_argument('--lora_targets', type=str, default='coarse,fine,backbone_stage3',
                        help='comma-separated: coarse,fine,backbone_stage2,backbone_stage3,backbone_all')

    # Stable default: distill-first, keep clean ability, small supervised anchor.
    parser.add_argument('--loss_lowlight_distill', type=float, default=1.0)
    parser.add_argument('--loss_clean_keep', type=float, default=0.7)
    parser.add_argument('--loss_task_lowlight', type=float, default=0.15)
    parser.add_argument('--loss_task_clean', type=float, default=0.05)

    # Stable default: mild-to-moderate low-light degradation.
    parser.add_argument('--lowlight_gamma_min', type=float, default=1.6)
    parser.add_argument('--lowlight_gamma_max', type=float, default=2.6)
    parser.add_argument('--lowlight_scale_min', type=float, default=0.35)
    parser.add_argument('--lowlight_scale_max', type=float, default=0.65)
    parser.add_argument('--noise_std_min', type=float, default=0.005)
    parser.add_argument('--noise_std_max', type=float, default=0.03)

    parser.add_argument('--true_lr', type=float, default=5e-4,
                        help='LoRA optimizer lr. Set <=1e-3 for stable training.')

    parser = pl.Trainer.add_argparse_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()

    config = get_cfg_defaults()
    config.merge_from_file(args.main_cfg_path)
    config.merge_from_file(args.data_cfg_path)

    if config.LOFTR.COARSE.NPE is None:
        config.LOFTR.COARSE.NPE = [832, 832, 832, 832]

    pl.seed_everything(config.TRAINER.SEED)

    args.gpus = _n_gpus = setup_gpus(args.gpus)
    config.TRAINER.WORLD_SIZE = _n_gpus * args.num_nodes
    config.TRAINER.TRUE_BATCH_SIZE = config.TRAINER.WORLD_SIZE * args.batch_size
    _scaling = config.TRAINER.TRUE_BATCH_SIZE / config.TRAINER.CANONICAL_BS
    config.TRAINER.SCALING = _scaling

    # Distillation+LoRA is usually more stable with a fixed small LR than canonical scaling.
    config.TRAINER.TRUE_LR = args.true_lr
    config.TRAINER.WARMUP_STEP = max(100, math.floor(config.TRAINER.WARMUP_STEP / max(_scaling, 1e-6)))

    if args.disable_mp:
        config.LOFTR.MP = False

    profiler = build_profiler(args.profiler_name)

    model = PL_LoFTR_Dark3RLoRA(
        config=config,
        pretrained_ckpt=args.ckpt_path,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=args.lora_targets,
        loss_lowlight_distill=args.loss_lowlight_distill,
        loss_clean_keep=args.loss_clean_keep,
        loss_task_lowlight=args.loss_task_lowlight,
        loss_task_clean=args.loss_task_clean,
        lowlight_gamma_min=args.lowlight_gamma_min,
        lowlight_gamma_max=args.lowlight_gamma_max,
        lowlight_scale_min=args.lowlight_scale_min,
        lowlight_scale_max=args.lowlight_scale_max,
        noise_std_min=args.noise_std_min,
        noise_std_max=args.noise_std_max,
        profiler=profiler,
    )

    data_module = MultiSceneDataModule(args, config)

    logger = TensorBoardLogger(save_dir='logs/tb_logs', name=args.exp_name, default_hp_metric=False)
    ckpt_dir = Path(logger.log_dir) / 'checkpoints'

    ckpt_callback = ModelCheckpoint(
        save_top_k=-1,
        save_last=True,
        every_n_epochs=1,
        dirpath=str(ckpt_dir),
        filename='{epoch}',
    )
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks = [lr_monitor]
    if not args.disable_ckpt:
        callbacks.append(ckpt_callback)

    trainer = pl.Trainer.from_argparse_args(
        args,
        gradient_clip_val=config.TRAINER.GRADIENT_CLIPPING,
        callbacks=callbacks,
        logger=logger,
        sync_batchnorm=config.TRAINER.WORLD_SIZE > 0,
        replace_sampler_ddp=False,
        reload_dataloaders_every_epoch=False,
        weights_summary='full',
        profiler=profiler,
    )

    loguru_logger.info('Start Dark3R-style LoRA distillation training for EfficientLoFTR!')
    trainer.fit(model, datamodule=data_module)


if __name__ == '__main__':
    main()
