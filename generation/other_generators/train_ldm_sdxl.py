#!/usr/bin/env python3
# Later version of the generator code: the script that produced the paper's pool was edited after
# generation and is not recoverable (see generation/README.md). Paths replaced by $MDP_* placeholders.
# sha256 of this server copy: 75c576e02e74b2ef9c93dc9a41cca8ce40a3400de3ca68ac2fe03aa7d218ea97
"""
Train a Latent Diffusion Model using Stable Diffusion XL (SDXL) architecture.
Uses SDXL UNet with PROPER dual CLIP text encoder conditioning.

Architecture: SDXL (UNet-based)
- VAE: stabilityai/sdxl-vae (4 latent channels)
- Denoiser: UNet2DConditionModel with dual CLIP text conditioning
- Text Encoders: CLIPTextModel (text_encoder) + CLIPTextModelWithProjection (text_encoder_2)
- Scheduler: DDPM (epsilon prediction)

Key: Class conditioning is done via descriptive text prompts through both CLIP encoders,
matching how SDXL was originally trained (text-to-image). This properly utilizes the
pretrained SDXL weights, including added_cond_kwargs (text_embeds + time_ids).

Usage:
    python src/generation/train_ldm_sdxl.py \
        --data_path data/cbis-ddsm/train \
        --output_dir models/ldm_sdxl_mammography \
        --batch_size 8 \
        --epochs 25 \
        --learning_rate 1e-4 \
        --device cuda
"""

import os
import sys
import argparse
import math
from pathlib import Path
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
)
from diffusers.optimization import get_cosine_schedule_with_warmup
from transformers import CLIPTextModel, CLIPTextModelWithProjection, AutoTokenizer
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration


CLASS_PROMPTS = {
    0: "a grayscale mammogram showing a malignant breast mass",
    1: "a grayscale mammogram showing a benign breast mass",
}


def parse_args():
    parser = argparse.ArgumentParser(description='Train SDXL LDM for mammography')

    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to training data (ImageFolder format)')
    parser.add_argument('--output_dir', type=str, default='models/ldm_sdxl_mammography',
                        help='Output directory for model checkpoints')

    parser.add_argument('--image_size', type=int, default=256,
                        help='Image size (256 to match ccnet preprocessing)')
    parser.add_argument('--pretrained_model', type=str,
                        default='stabilityai/stable-diffusion-xl-base-1.0',
                        help='Pretrained SDXL model to fine-tune')

    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size (SDXL is large; 8 recommended for 24GB)')
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4,
                        help='Gradient accumulation (effective batch = batch_size * this)')
    parser.add_argument('--warmup_steps', type=int, default=500)

    parser.add_argument('--num_train_timesteps', type=int, default=1000)

    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--mixed_precision', type=str, default='fp16',
                        choices=['no', 'fp16', 'bf16'])
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=True,
                        help='Enable gradient checkpointing (essential for SDXL)')

    parser.add_argument('--save_every', type=int, default=10)
    parser.add_argument('--resume_from', type=str, default=None)
    parser.add_argument('--num_classes', type=int, default=2)

    parser.add_argument('--use_lora', action='store_true', default=True)
    parser.add_argument('--no_lora', action='store_true')
    parser.add_argument('--lora_rank', type=int, default=32)
    parser.add_argument('--lora_alpha', type=float, default=64)

    parser.add_argument('--scale_factor', type=float, default=None,
                        help='VAE latent scaling factor. If None, uses native SDXL scale.')

    parser.add_argument('--snr_gamma', type=float, default=5.0)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--clip_grad_norm', type=float, default=1.0)

    return parser.parse_args()


def encode_prompt_sdxl(tokenizers, text_encoders, prompt, device, dtype):
    """
    Encode a single prompt through both SDXL CLIP text encoders.
    Returns (prompt_embeds, pooled_prompt_embeds).
    """
    prompt_embeds_list = []

    for tokenizer, text_encoder in zip(tokenizers, text_encoders):
        text_inputs = tokenizer(
            [prompt],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(device)

        with torch.no_grad():
            outputs = text_encoder(
                text_input_ids,
                output_hidden_states=True,
                return_dict=False,
            )

        pooled_output = outputs[0]
        hidden_states = outputs[-1][-2]
        prompt_embeds_list.append(hidden_states)

    prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)
    pooled_prompt_embeds = pooled_output.view(1, -1)
    return prompt_embeds.squeeze(0).to(dtype), pooled_prompt_embeds.squeeze(0).to(dtype)


def precompute_class_embeddings(tokenizers, text_encoders, class_prompts, device, dtype):
    """Pre-compute text embeddings for all class prompts."""
    print("\nPre-computing text embeddings for class prompts...")
    embeddings = {}
    for class_idx, prompt in class_prompts.items():
        prompt_embeds, pooled_embeds = encode_prompt_sdxl(
            tokenizers, text_encoders, prompt, device, dtype
        )
        embeddings[class_idx] = {
            'prompt_embeds': prompt_embeds,
            'pooled_prompt_embeds': pooled_embeds,
        }
        print(f"  Class {class_idx}: \"{prompt}\"")
        print(f"    prompt_embeds: {prompt_embeds.shape}, pooled: {pooled_embeds.shape}")
    return embeddings


def get_batch_embeddings(labels, precomputed_embeddings, device):
    """Look up pre-computed embeddings for a batch of labels."""
    prompt_embeds = torch.stack([
        precomputed_embeddings[label.item()]['prompt_embeds'] for label in labels
    ]).to(device)
    pooled_prompt_embeds = torch.stack([
        precomputed_embeddings[label.item()]['pooled_prompt_embeds'] for label in labels
    ]).to(device)
    return prompt_embeds, pooled_prompt_embeds


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "training_config.json"
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)

    use_lora = args.use_lora and not args.no_lora

    print("=" * 60)
    print("SDXL LDM Training for Mammography (Proper Text Conditioning)")
    print("=" * 60)
    print(f"Data path: {args.data_path}")
    print(f"Output dir: {args.output_dir}")
    print(f"Image size: {args.image_size}")
    print(f"Pretrained model: {args.pretrained_model}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size} (effective: {args.batch_size * args.gradient_accumulation_steps})")
    print(f"Scale factor: {args.scale_factor if args.scale_factor else 'auto (native SDXL)'}")
    print(f"Mixed precision: {args.mixed_precision}")
    print(f"LoRA: {'Yes (rank={}, alpha={})'.format(args.lora_rank, args.lora_alpha) if use_lora else 'No'}")
    print(f"Class prompts: {CLASS_PROMPTS}")
    print("=" * 60)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=ProjectConfiguration(project_dir=str(output_dir)),
    )

    device = accelerator.device
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    print(f"Using device: {device}, weight dtype: {weight_dtype}")

    # --- Load text encoders and pre-compute embeddings ---
    print("\nLoading SDXL text encoders...")
    tokenizer_one = AutoTokenizer.from_pretrained(
        args.pretrained_model, subfolder="tokenizer", use_fast=False
    )
    tokenizer_two = AutoTokenizer.from_pretrained(
        args.pretrained_model, subfolder="tokenizer_2", use_fast=False
    )
    text_encoder_one = CLIPTextModel.from_pretrained(
        args.pretrained_model, subfolder="text_encoder", torch_dtype=weight_dtype
    ).to(device)
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
        args.pretrained_model, subfolder="text_encoder_2", torch_dtype=weight_dtype
    ).to(device)

    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)

    tokenizers = [tokenizer_one, tokenizer_two]
    text_encoders = [text_encoder_one, text_encoder_two]

    precomputed_embeddings = precompute_class_embeddings(
        tokenizers, text_encoders, CLASS_PROMPTS, device, weight_dtype
    )

    del text_encoder_one, text_encoder_two, text_encoders
    torch.cuda.empty_cache()
    print("Text encoders unloaded (embeddings pre-computed)")

    # --- Data transforms ---
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    print(f"\nLoading dataset from {args.data_path}...")
    dataset = datasets.ImageFolder(args.data_path, transform=transform)
    print(f"Dataset loaded: {len(dataset)} images")
    print(f"Classes: {dataset.classes}")
    print(f"Class to idx: {dataset.class_to_idx}")

    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )

    # --- Load VAE ---
    print("\nLoading SDXL VAE...")
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model, subfolder="vae", torch_dtype=torch.float32,
    )
    vae.requires_grad_(False)
    vae = vae.to(device)

    vae_scale_factor = vae.config.scaling_factor
    scale_factor = args.scale_factor if args.scale_factor is not None else vae_scale_factor
    print(f"VAE loaded (fp32). Native scale_factor: {vae_scale_factor}, using: {scale_factor}")

    # --- Load UNet ---
    print(f"\nLoading SDXL UNet from {args.pretrained_model}...")
    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model, subfolder="unet", torch_dtype=torch.float32,
    )

    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
        print("Gradient checkpointing enabled")

    # --- Apply LoRA ---
    if use_lora:
        try:
            from peft import LoraConfig, get_peft_model
            lora_config = LoraConfig(
                r=args.lora_rank, lora_alpha=args.lora_alpha,
                target_modules=["to_k", "to_q", "to_v", "to_out.0"],
                lora_dropout=0.05,
            )
            unet = get_peft_model(unet, lora_config)
            print(f"LoRA applied: rank={args.lora_rank}, alpha={args.lora_alpha}")
            unet.print_trainable_parameters()
        except ImportError:
            print("WARNING: peft not installed. Running full fine-tuning.")
            use_lora = False

    num_params = sum(p.numel() for p in unet.parameters())
    trainable_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    print(f"Total parameters: {num_params:,} ({num_params / 1e9:.2f}B)")
    print(f"Trainable parameters: {trainable_params:,}")

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=args.num_train_timesteps,
        beta_schedule="scaled_linear",
        prediction_type="epsilon",
    )

    trainable_params_list = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params_list, lr=args.learning_rate,
        betas=(0.9, 0.999), weight_decay=0.01,
    )

    num_update_steps = len(dataloader) * args.epochs // args.gradient_accumulation_steps
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps,
        num_training_steps=num_update_steps,
    )

    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, dataloader, lr_scheduler
    )

    start_epoch = 0
    if args.resume_from:
        print(f"\nResuming from {args.resume_from}")
        accelerator.load_state(args.resume_from)
        start_epoch = int(Path(args.resume_from).name.split('_')[-1])

    # Construct time_ids: [orig_h, orig_w, crop_top, crop_left, target_h, target_w]
    add_time_ids = torch.tensor(
        [args.image_size, args.image_size, 0, 0, args.image_size, args.image_size],
        dtype=weight_dtype, device=device
    )

    print("\n" + "=" * 60)
    print("Starting SDXL training with proper text conditioning...")
    print("=" * 60)

    global_step = 0
    for epoch in range(start_epoch, args.epochs):
        unet.train()
        epoch_loss = 0.0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for batch_idx, (images, labels) in enumerate(progress_bar):
            with accelerator.accumulate(unet):
                with torch.no_grad():
                    if images.shape[1] == 1:
                        images_rgb = images.repeat(1, 3, 1, 1)
                    else:
                        images_rgb = images
                    latents = vae.encode(images_rgb.float()).latent_dist.sample()
                    latents = latents * scale_factor

                batch_size = latents.shape[0]
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (batch_size,), device=device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                prompt_embeds, pooled_prompt_embeds = get_batch_embeddings(
                    labels, precomputed_embeddings, device
                )

                batch_time_ids = add_time_ids.unsqueeze(0).expand(batch_size, -1)
                unet_added_conditions = {
                    "time_ids": batch_time_ids,
                    "text_embeds": pooled_prompt_embeds,
                }

                noise_pred = unet(
                    sample=noisy_latents,
                    timestep=timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=unet_added_conditions,
                    return_dict=False,
                )[0]

                if args.snr_gamma is not None:
                    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)
                    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod[timesteps])
                    sqrt_one_minus = torch.sqrt(1.0 - alphas_cumprod[timesteps])
                    snr = (sqrt_alphas_cumprod / sqrt_one_minus) ** 2
                    mse_loss_weights = (
                        torch.stack([snr, args.snr_gamma * torch.ones_like(timesteps)], dim=0)
                        .max(dim=0)[0] / snr
                    )
                    loss = F.mse_loss(noise_pred, noise, reduction='none')
                    loss = loss.mean(dim=list(range(1, len(loss.shape))))
                    loss = (loss * mse_loss_weights).mean()
                else:
                    loss = F.mse_loss(noise_pred, noise)

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params_list, args.clip_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{lr_scheduler.get_last_lr()[0]:.2e}'
            })

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")

        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_path = output_dir / f"checkpoint_epoch_{epoch + 1}"
            accelerator.save_state(str(save_path))
            print(f"Checkpoint saved to {save_path}")

            unwrapped_unet = accelerator.unwrap_model(unet)
            save_dict = {'unet': unwrapped_unet.state_dict()}
            if use_lora:
                save_dict['lora_state_dict'] = {
                    k: v for k, v in unwrapped_unet.state_dict().items()
                    if 'lora' in k.lower()
                }
            torch.save(save_dict, output_dir / f"model_epoch_{epoch + 1}.pt")

    print("\nSaving final model...")
    unwrapped_unet = accelerator.unwrap_model(unet)
    save_dict = {'unet': unwrapped_unet.state_dict()}
    if use_lora:
        save_dict['lora_state_dict'] = {
            k: v for k, v in unwrapped_unet.state_dict().items()
            if 'lora' in k.lower()
        }
    torch.save(save_dict, output_dir / "model_final.pt")

    training_info = {
        'epochs': args.epochs,
        'final_loss': avg_loss,
        'image_size': args.image_size,
        'num_classes': args.num_classes,
        'class_names': dataset.classes,
        'class_prompts': CLASS_PROMPTS,
        'pretrained_model': args.pretrained_model,
        'scale_factor': scale_factor,
        'architecture': 'SDXL-UNet-TextCond-LoRA' if use_lora else 'SDXL-UNet-TextCond',
        'conditioning': 'dual_clip_text_encoders',
        'scheduler': 'DDPM',
        'use_lora': use_lora,
        'lora_rank': args.lora_rank if use_lora else None,
        'timestamp': datetime.now().isoformat(),
    }
    with open(output_dir / "training_info.json", 'w') as f:
        json.dump(training_info, f, indent=2)

    print("\n" + "=" * 60)
    print("SDXL Training completed!")
    print(f"Model saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
