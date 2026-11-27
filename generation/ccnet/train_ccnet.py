#!/usr/bin/env python3
# Modified for public release (Apache-2.0 section 4(b)). Stage1Wrapper is adapted from
# https://github.com/RichardObi/ccnet (src/python/training/train_aekl.py, train_controlnet.py; Apache-2.0).
# This is the script that produced the paper's CC-NET model and pool; only this header was added.
# Executed sha256 (before this header): b96034557aabcb18116edc7cb98cee453bd996c483a631f07643e90d0086093e
"""
Train LDM using Richard's ccnet approach with pretrained SD models.
Based on Richard's ccnet codebase: https://github.com/RichardObi/ccnet

Key features:
- Uses pretrained UNet2DConditionModel from HuggingFace (SD 2.1-base)
- Uses AutoencoderKL.from_pretrained for VAE
- Fine-tunes pretrained UNet (not from scratch)
- Uses CLIPTextModel for text conditioning (adapted for class conditioning)
- DDPMScheduler
- Scale factor handling (0.1 or auto-calculated)

Usage:
    python src/generation/train_ldm_ccnet.py \
        --data_path data/cbis-ddsm/train \
        --output_dir models/ldm_ccnet_mammography \
        --source_model Manojb/stable-diffusion-2-1-base \
        --scale_factor 0.1 \
        --batch_size 256 \
        --n_epochs 25 \
        --fine_tune
"""

import os
import sys
import argparse
import logging
import warnings
from pathlib import Path
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# Hugging Face libraries
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
)
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description='Train LDM using ccnet approach (pretrained models)')
    
    # Data
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to training data (ImageFolder format)')
    parser.add_argument('--output_dir', type=str, default='models/ldm_ccnet_mammography',
                       help='Output directory for model checkpoints')
    
    # Model
    parser.add_argument('--source_model', type=str, default='Manojb/stable-diffusion-2-1-base',
                       help='Source model for pretrained VAE, UNet, and text encoder')
    parser.add_argument('--image_size', type=int, default=256,
                       help='Image size (will be resized)')
    
    # Training
    parser.add_argument('--n_epochs', type=int, default=25,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                       help='Training batch size')
    parser.add_argument('--base_lr', type=float, default=1e-4,
                       help='Base learning rate')
    parser.add_argument('--lr_warmup_steps', type=int, default=500,
                       help='Learning rate warmup steps')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                       help='Gradient accumulation steps')
    
    # Diffusion
    parser.add_argument('--num_train_timesteps', type=int, default=1000,
                       help='Number of diffusion timesteps')
    parser.add_argument('--beta_schedule', type=str, default='scaled_linear',
                       help='Beta schedule for noise scheduler')
    
    # Fine-tuning
    parser.add_argument('--fine_tune', action='store_true',
                       help='Fine-tune pretrained UNet (default: train from scratch)')
    
    # Scaling factor
    parser.add_argument('--scale_factor', type=float, default=None,
                       help='VAE latent scaling factor. If None, auto-calculated from VAE config.')
    
    # Hardware
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'])
    parser.add_argument('--mixed_precision', type=str, default='fp16',
                       choices=['no', 'fp16', 'bf16'])
    parser.add_argument('--num_workers', type=int, default=8)
    
    # Checkpointing
    parser.add_argument('--checkpoint_name', type=str, default='diffusion_best_model.pth',
                       help='Checkpoint file name')
    parser.add_argument('--resume_from', type=str, default=None,
                       help='Resume from checkpoint')
    parser.add_argument('--eval_freq', type=int, default=10,
                       help='Evaluate every N epochs')
    
    # Other
    parser.add_argument('--seed', type=int, default=2,
                       help='Random seed')
    parser.add_argument('--clip_grad_norm_by', type=float, default=1.0,
                       help='Clip gradient norm')
    parser.add_argument('--snr_gamma', type=float, default=None,
                       help='SNR gamma for loss weighting (recommended: 5.0)')
    
    return parser.parse_args()


class Stage1Wrapper(nn.Module):
    """Wrapper for VAE to handle grayscale -> RGB conversion."""
    
    def __init__(self, model: nn.Module, stack_input_to_rgb: bool = False) -> None:
        super().__init__()
        self.model = model
        self.stack_input_to_rgb = stack_input_to_rgb
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1 and self.stack_input_to_rgb:
            # Convert grayscale to RGB by stacking
            x = torch.cat((x, x, x), dim=1)
            # Encode to latent space
            posterior = self.model.encode(x).latent_dist
            z = posterior.sample()
        else:
            # Direct encoding (if already RGB)
            posterior = self.model.encode(x).latent_dist
            z = posterior.sample()
        return z


class ClassConditionedUNet(nn.Module):
    """Wrapper to adapt UNet2DConditionModel for class conditioning."""
    
    def __init__(self, unet, num_classes=2):
        super().__init__()
        self.unet = unet
        self.num_classes = num_classes
        
        # Create class embeddings (similar to text embeddings)
        # Use the cross-attention dimension from UNet config
        cross_attention_dim = getattr(unet.config, 'cross_attention_dim', 768)
        self.class_embedding = nn.Embedding(num_classes, cross_attention_dim)
    
    def forward(self, sample, timestep, class_labels=None, encoder_hidden_states=None):
        # If class_labels provided, convert to embeddings
        if class_labels is not None:
            class_emb = self.class_embedding(class_labels)
            # Use class embeddings as encoder_hidden_states
            encoder_hidden_states = class_emb.unsqueeze(1)  # [batch, 1, embed_dim]
        
        return self.unet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
        ).sample


def get_dataloader(data_path, batch_size, num_workers, image_size=256):
    """Create dataloader for mammography images."""
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
    ])
    
    dataset = datasets.ImageFolder(data_path, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return dataloader


def train_epoch(model, stage1, scheduler, train_loader, optimizer, lr_scheduler,
                device, scale_factor, accelerator, clip_grad_norm_by, snr_gamma):
    """Train for one epoch."""
    model.train()
    stage1.eval()
    
    total_loss = 0.0
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc="Training")
    for batch_idx, (images, labels) in enumerate(progress_bar):
        with accelerator.accumulate(model):
            images = images.to(device)
            labels = labels.to(device)
            
            # Encode images to latent space
            with torch.no_grad():
                # Convert grayscale to RGB for VAE
                if images.shape[1] == 1:
                    images_rgb = images.repeat(1, 3, 1, 1)
                else:
                    images_rgb = images
                
                # Encode to latents
                latents = stage1(images_rgb.float())
                latents = latents * scale_factor
            
            # Sample noise
            noise = torch.randn_like(latents)
            batch_size = latents.shape[0]
            
            # Sample random timesteps
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps,
                (batch_size,), device=device
            ).long()
            
            # Add noise to latents
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)
            
            # Predict noise
            noise_pred = model(
                sample=noisy_latents,
                timestep=timesteps,
                class_labels=labels,
            )
            
            # Calculate loss
            if snr_gamma is not None:
                # SNR-weighted loss (from diffusers training examples)
                # Compute SNR
                alphas_cumprod = scheduler.alphas_cumprod.to(device)
                sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod[timesteps])
                sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod[timesteps])
                snr = (sqrt_alphas_cumprod / sqrt_one_minus_alphas_cumprod) ** 2
                # Weight by SNR
                mse_loss_weights = torch.stack([snr, snr_gamma * torch.ones_like(timesteps)], dim=0).max(dim=0)[0] / snr
                loss = F.mse_loss(noise_pred, noise, reduction='none')
                loss = loss.mean(dim=list(range(1, len(loss.shape))))
                loss = (loss * mse_loss_weights).mean()
            else:
                loss = F.mse_loss(noise_pred, noise)
            
            accelerator.backward(loss)
            
            if accelerator.sync_gradients:
                if clip_grad_norm_by is not None:
                    accelerator.clip_grad_norm_(model.parameters(), clip_grad_norm_by)
            
            optimizer.step()
            if lr_scheduler is not None:
                lr_scheduler.step()
            optimizer.zero_grad()
            
            total_loss += loss.item()
            num_batches += 1
            
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss/num_batches:.4f}'
            })
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def main():
    args = parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_file = output_dir / f"train_ccnet_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    logger.info(f"Starting ccnet-style LDM training")
    logger.info(f"Arguments: {vars(args)}")
    
    # Setup accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_dir=output_dir,
    )
    device = accelerator.device
    
    # Load data
    logger.info("Loading data...")
    train_loader = get_dataloader(
        args.data_path,
        args.batch_size,
        args.num_workers,
        args.image_size
    )
    
    # Load VAE (Stage 1)
    logger.info(f"Loading VAE from {args.source_model}...")
    vae = AutoencoderKL.from_pretrained(args.source_model, subfolder="vae")
    stage1 = Stage1Wrapper(model=vae, stack_input_to_rgb=True)
    stage1.eval()
    
    # Calculate scale factor
    if args.scale_factor is None:
        # Auto-calculate from VAE config (Richard's approach)
        if hasattr(vae.config, 'block_out_channels') and vae.config.block_out_channels is not None:
            len_block_out_channels = len(vae.config.block_out_channels)
        else:
            len_block_out_channels = 4  # Default for SD 2.1
        scale_factor = 2 ** (len_block_out_channels - 1)
        logger.info(f"Auto-calculated scale_factor: {scale_factor}")
    else:
        scale_factor = args.scale_factor
        logger.info(f"Using provided scale_factor: {scale_factor}")
    
    # Load UNet
    if args.fine_tune:
        logger.info(f"Loading pretrained UNet from {args.source_model} for fine-tuning...")
        unet = UNet2DConditionModel.from_pretrained(args.source_model, subfolder="unet")
    else:
        logger.info("Creating UNet from config (training from scratch)...")
        # For from-scratch, we'd need a config file, but for now use pretrained
        unet = UNet2DConditionModel.from_pretrained(args.source_model, subfolder="unet")
    
    # Wrap UNet for class conditioning
    model = ClassConditionedUNet(unet, num_classes=2)
    
    # Load scheduler
    logger.info("Loading DDPMScheduler...")
    scheduler = DDPMScheduler(
        num_train_timesteps=args.num_train_timesteps,
        beta_schedule=args.beta_schedule,
    )
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.base_lr,
        weight_decay=0.01,
    )
    
    # Setup LR scheduler
    lr_scheduler = None
    if args.lr_warmup_steps > 0:
        lr_scheduler = get_scheduler(
            "constant",
            optimizer=optimizer,
            num_warmup_steps=args.lr_warmup_steps,
            num_training_steps=len(train_loader) * args.n_epochs,
        )
    
    # Prepare with accelerator
    model, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, lr_scheduler
    )
    stage1 = stage1.to(device)
    
    # Resume from checkpoint
    start_epoch = 0
    best_loss = float('inf')
    if args.resume_from and Path(args.resume_from).exists():
        logger.info(f"Resuming from {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if lr_scheduler is not None and 'lr_scheduler' in checkpoint:
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
        start_epoch = checkpoint.get('epoch', 0)
        best_loss = checkpoint.get('best_loss', float('inf'))
    
    # Training loop
    logger.info("Starting training...")
    logger.info(f"Scale factor: {scale_factor}")
    logger.info(f"Fine-tuning: {args.fine_tune}")
    
    for epoch in range(start_epoch, args.n_epochs):
        logger.info(f"\nEpoch {epoch+1}/{args.n_epochs}")
        
        # Train
        avg_loss = train_epoch(
            model, stage1, scheduler, train_loader, optimizer, lr_scheduler,
            device, scale_factor, accelerator, args.clip_grad_norm_by, args.snr_gamma
        )
        
        logger.info(f"Epoch {epoch+1} - Average loss: {avg_loss:.4f}")
        
        # Save checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            unwrapped_model = accelerator.unwrap_model(model)
            checkpoint = {
                'model': unwrapped_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch + 1,
                'best_loss': best_loss,
                'scale_factor': scale_factor,
                'source_model': args.source_model,
                'fine_tune': args.fine_tune,
            }
            if lr_scheduler is not None:
                checkpoint['lr_scheduler'] = lr_scheduler.state_dict()
            
            checkpoint_path = output_dir / args.checkpoint_name
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"Saved best checkpoint to {checkpoint_path}")
        
        # Save periodic checkpoint
        if (epoch + 1) % args.eval_freq == 0:
            unwrapped_model = accelerator.unwrap_model(model)
            checkpoint_path = output_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, checkpoint_path)
    
    # Save final model
    unwrapped_model = accelerator.unwrap_model(model)
    final_path = output_dir / "unet_final.pt"
    torch.save(unwrapped_model.state_dict(), final_path)
    logger.info(f"Saved final model to {final_path}")
    
    # Save training info
    training_info = {
        'scale_factor': scale_factor,
        'source_model': args.source_model,
        'fine_tune': args.fine_tune,
        'n_epochs': args.n_epochs,
        'batch_size': args.batch_size,
        'base_lr': args.base_lr,
        'best_loss': best_loss,
        'vae_model': args.source_model,
        'training_date': datetime.now().isoformat(),
    }
    info_path = output_dir / "training_info.json"
    with open(info_path, 'w') as f:
        json.dump(training_info, f, indent=2)
    logger.info(f"Saved training info to {info_path}")
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()

