#!/usr/bin/env python3
# Later version of the generator code: the script that produced the paper's pool was edited after
# generation and is not recoverable (see generation/README.md). Paths replaced by $MDP_* placeholders.
# sha256 of this server copy: 13923731aee5678c082e98168bd9e9f4cb636b8a1de697323ead6966de271451
"""
Train a Latent Diffusion Model using the NATIVE MedFusion architecture.
Based on: https://github.com/mueller-franzes/medfusion

MedFusion is a two-stage approach:
  Stage 1: Train custom VAE (emb_channels=8) - run medfusion/scripts/train_mammography_vae.py
  Stage 2: Train diffusion UNet in latent space (this script)

Architecture: MedFusion (Custom VAE + Custom UNet)
- VAE: Custom MedFusion VAE (emb_channels=8, NOT Stable Diffusion VAE)
- Denoiser: MedFusion UNet (in_ch=8, out_ch=8) - NOT SD's UNet2DConditionModel
- Conditioning: LabelEmbedder (emb_dim=1024, 2 classes: benign/malignant)
- Scheduler: GaussianNoiseScheduler (scaled_linear schedule)
- Pipeline: MedFusion DiffusionPipeline (PyTorch Lightning)

IMPORTANT: Requires a trained MedFusion VAE checkpoint from Stage 1.

Usage:
    python src/generation/train_ldm_medfusion.py \
        --data_path data/cbis-ddsm/train \
        --vae_checkpoint runs/mammography_vae_XXXXXX/last.ckpt \
        --output_dir models/ldm_medfusion_mammography \
        --batch_size 32 \
        --epochs 100 \
        --gpus 1
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import json

import torch
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

medfusion_path = str(Path(__file__).parent.parent.parent / "medfusion")
if medfusion_path not in sys.path:
    sys.path.insert(0, medfusion_path)

from medical_diffusion.data.datamodules import SimpleDataModule
from medical_diffusion.data.datasets.mammography_dataset import MammographyDataset
from medical_diffusion.models.pipelines import DiffusionPipeline
from medical_diffusion.models.estimators import UNet
from medical_diffusion.models.noise_schedulers import GaussianNoiseScheduler
from medical_diffusion.models.embedders import LabelEmbedder, TimeEmbbeding
from medical_diffusion.models.embedders.latent_embedders import VAE

import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')


def parse_args():
    parser = argparse.ArgumentParser(description='Train MedFusion LDM (native architecture) for mammography')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to training data (with is_benign_true/is_benign_false folders)')
    parser.add_argument('--val_data_path', type=str, default=None,
                        help='Path to validation data (default: <data_path>/../test)')
    parser.add_argument('--vae_checkpoint', type=str, required=True,
                        help='Path to trained MedFusion VAE checkpoint from Stage 1')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: models/ldm_medfusion_mammography)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--image_size', type=int, default=256,
                        help='Image size (must match VAE training)')
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--timesteps', type=int, default=1000)
    parser.add_argument('--guidance_dropout', type=float, default=0.5,
                        help='Classifier-free guidance dropout rate')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.output_dir is None:
        current_time = datetime.now().strftime("%Y_%m_%d_%H%M%S")
        path_run_dir = Path('models') / f'ldm_medfusion_mammography_{current_time}'
    else:
        path_run_dir = Path(args.output_dir)
    path_run_dir.mkdir(parents=True, exist_ok=True)

    accelerator_type = 'gpu' if torch.cuda.is_available() and args.gpus > 0 else 'cpu'
    devices = args.gpus if accelerator_type == 'gpu' else None

    print("=" * 60)
    print("MedFusion LDM Training for Mammography (Native Architecture)")
    print("=" * 60)
    print(f"Data path: {args.data_path}")
    print(f"VAE checkpoint: {args.vae_checkpoint}")
    print(f"Output dir: {path_run_dir}")
    print(f"Image size: {args.image_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Accelerator: {accelerator_type}")
    print()
    print("Architecture:")
    print("  VAE: Custom MedFusion VAE (emb_channels=8)")
    print("  UNet: MedFusion UNet (in_ch=8, out_ch=8, 2D)")
    print("  Conditioning: LabelEmbedder (emb_dim=1024, 2 classes)")
    print("  Scheduler: GaussianNoiseScheduler (scaled_linear)")
    print("=" * 60)

    # --- Load Data ---
    print("\nLoading training dataset...")
    ds_train = MammographyDataset(
        path_root=args.data_path,
        crawler_ext='png',
        augment_horizontal_flip=True,
        augment_vertical_flip=False,
        image_resize=args.image_size
    )
    print(f"Training dataset size: {len(ds_train)} samples")

    val_path = args.val_data_path or str(Path(args.data_path).parent / 'test')
    print(f"\nLoading validation dataset from: {val_path}")
    ds_val = MammographyDataset(
        path_root=val_path,
        crawler_ext='png',
        augment_horizontal_flip=False,
        augment_vertical_flip=False,
        image_resize=args.image_size
    )
    print(f"Validation dataset size: {len(ds_val)} samples")

    dm = SimpleDataModule(
        ds_train=ds_train,
        ds_val=ds_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # --- Model Components (native MedFusion) ---
    cond_embedder = LabelEmbedder
    cond_embedder_kwargs = {
        'emb_dim': 1024,
        'num_classes': 2
    }

    time_embedder = TimeEmbbeding
    time_embedder_kwargs = {'emb_dim': 1024}

    noise_estimator = UNet
    noise_estimator_kwargs = {
        'in_ch': 8,
        'out_ch': 8,
        'spatial_dims': 2,
        'hid_chs': [256, 256, 512, 1024],
        'kernel_sizes': [3, 3, 3, 3],
        'strides': [1, 2, 2, 2],
        'time_embedder': time_embedder,
        'time_embedder_kwargs': time_embedder_kwargs,
        'cond_embedder': cond_embedder,
        'cond_embedder_kwargs': cond_embedder_kwargs,
        'deep_supervision': False,
        'use_res_block': True,
        'use_attention': 'none',
    }

    noise_scheduler = GaussianNoiseScheduler
    noise_scheduler_kwargs = {
        'timesteps': args.timesteps,
        'beta_start': 0.002,
        'beta_end': 0.02,
        'schedule_strategy': 'scaled_linear'
    }

    latent_embedder = VAE
    latent_embedder_checkpoint = args.vae_checkpoint

    print("\nInitializing MedFusion DiffusionPipeline...")
    pipeline = DiffusionPipeline(
        noise_estimator=noise_estimator,
        noise_estimator_kwargs=noise_estimator_kwargs,
        noise_scheduler=noise_scheduler,
        noise_scheduler_kwargs=noise_scheduler_kwargs,
        latent_embedder=latent_embedder,
        latent_embedder_checkpoint=latent_embedder_checkpoint,
        estimator_objective='x_T',
        estimate_variance=False,
        use_self_conditioning=False,
        use_ema=False,
        classifier_free_guidance_dropout=args.guidance_dropout,
        do_input_centering=False,
        clip_x0=False,
        sample_every_n_steps=1000
    )

    # --- Training ---
    checkpointing = ModelCheckpoint(
        dirpath=str(path_run_dir),
        monitor='val/loss',
        every_n_train_steps=500,
        save_last=True,
        save_top_k=2,
        mode='min',
        filename='diffusion_{epoch}_{step}'
    )

    trainer = Trainer(
        accelerator=accelerator_type,
        devices=devices,
        default_root_dir=str(path_run_dir),
        callbacks=[checkpointing],
        max_epochs=args.epochs,
        log_every_n_steps=100,
        enable_progress_bar=True
    )

    # Save training info for generation
    training_info = {
        'image_size': args.image_size,
        'vae_checkpoint': str(args.vae_checkpoint),
        'vae_emb_channels': 8,
        'unet_in_ch': 8,
        'unet_out_ch': 8,
        'architecture': 'MedFusion-Native',
        'conditioning': 'LabelEmbedder (emb_dim=1024)',
        'scheduler': 'GaussianNoiseScheduler',
        'timesteps': args.timesteps,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'guidance_dropout': args.guidance_dropout,
        'timestamp': datetime.now().isoformat(),
    }
    with open(path_run_dir / "training_info.json", 'w') as f:
        json.dump(training_info, f, indent=2)

    print("\nStarting MedFusion diffusion training...")
    trainer.fit(pipeline, datamodule=dm)

    print("\n" + "=" * 60)
    print("MEDFUSION DIFFUSION TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Best checkpoint: {checkpointing.best_model_path}")
    print(f"Last checkpoint: {checkpointing.last_model_path}")
    print(f"\nNext step: Generate images using:")
    print(f"  python src/generation/generate_ldm_medfusion.py \\")
    print(f"    --checkpoint {checkpointing.best_model_path or checkpointing.last_model_path} \\")
    print(f"    --output_dir data/synthetic_ldm_medfusion \\")
    print(f"    --num_samples_per_class 1500")
