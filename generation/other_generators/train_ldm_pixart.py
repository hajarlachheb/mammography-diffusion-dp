#!/usr/bin/env python3
# Later version of the generator code: the script that produced the paper's pool was edited after
# generation and is not recoverable (see generation/README.md). Paths replaced by $MDP_* placeholders.
# sha256 of this server copy: a81681bc30869409724cdd7ce691881c66170e27ead5e4bd31e5c11bdc6c60fc
"""
Train a Latent Diffusion Model using PixArt Alpha architecture.
Uses DiT (Diffusion Transformer) with PROPER T5 text encoder conditioning.

Architecture: PixArt Alpha (Transformer-based)
- VAE: stabilityai/sd-vae-ft-mse (4 latent channels)
- Denoiser: PixArt DiT with T5 text conditioning
- Text Encoder: T5-XXL (4096-dim, seq_len=120)
- Scheduler: DDPM (epsilon prediction)

Key: Class conditioning is done via descriptive text prompts through T5 encoder,
matching how PixArt was originally trained (text-to-image). This properly utilizes
the pretrained PixArt weights and its caption_projection layer.

Usage:
    python src/generation/train_ldm_pixart.py \
        --data_path data/cbis-ddsm/train \
        --output_dir models/ldm_pixart_mammography \
        --batch_size 4 \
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
    PixArtTransformer2DModel,
    DDPMScheduler,
)
from diffusers.optimization import get_cosine_schedule_with_warmup
from transformers import T5EncoderModel, T5TokenizerFast
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration


CLASS_PROMPTS = {
    0: "a grayscale mammogram showing a malignant breast mass",
    1: "a grayscale mammogram showing a benign breast mass",
}

T5_MAX_LENGTH = 120  # PixArt expects max 120 tokens for caption


def parse_args():
    parser = argparse.ArgumentParser(description='Train PixArt Alpha LDM for mammography')

    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to training data (ImageFolder format)')
    parser.add_argument('--output_dir', type=str, default='models/ldm_pixart_mammography')

    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--pretrained_model', type=str,
                        default='PixArt-alpha/PixArt-XL-2-512x512')
    # PixArt hub tokenizer can break with newer transformers (tiktoken vs spiece).
    # google/t5-v1_1-xxl matches the T5-XXL encoder shipped with PixArt.
    parser.add_argument(
        '--tokenizer_name',
        type=str,
        default='google/t5-v1_1-xxl',
        help='T5 tokenizer id (default: google/t5-v1_1-xxl; same vocab family as PixArt T5-XXL)',
    )

    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size (PixArt is large; 4 recommended for 24GB)')
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8,
                        help='Gradient accumulation (effective batch = batch_size * this)')
    parser.add_argument('--warmup_steps', type=int, default=500)

    parser.add_argument('--num_train_timesteps', type=int, default=1000)

    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--mixed_precision', type=str, default='fp16',
                        choices=['no', 'fp16', 'bf16'])
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gradient_checkpointing', action='store_true', default=True)

    parser.add_argument('--save_every', type=int, default=10)
    parser.add_argument('--resume_from', type=str, default=None)
    parser.add_argument('--num_classes', type=int, default=2)

    parser.add_argument('--scale_factor', type=float, default=None,
                        help='VAE latent scaling factor. If None, uses VAE config default.')

    parser.add_argument('--snr_gamma', type=float, default=5.0)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--clip_grad_norm', type=float, default=1.0)

    return parser.parse_args()


def encode_prompt_t5(tokenizer, text_encoder, prompt, device, dtype, max_length=T5_MAX_LENGTH):
    """Encode a single prompt through T5 text encoder."""
    text_inputs = tokenizer(
        [prompt],
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        encoder_output = text_encoder(
            text_inputs.input_ids.to(device),
            attention_mask=text_inputs.attention_mask.to(device),
        )
    prompt_embeds = encoder_output.last_hidden_state
    return prompt_embeds.squeeze(0).to(dtype)


def precompute_class_embeddings(tokenizer, text_encoder, class_prompts, device, dtype):
    """Pre-compute T5 text embeddings for all class prompts."""
    print("\nPre-computing T5 text embeddings for class prompts...")
    embeddings = {}
    for class_idx, prompt in class_prompts.items():
        prompt_embeds = encode_prompt_t5(tokenizer, text_encoder, prompt, device, dtype)
        embeddings[class_idx] = prompt_embeds
        print(f"  Class {class_idx}: \"{prompt}\" -> {prompt_embeds.shape}")
    return embeddings


def get_batch_embeddings(labels, precomputed_embeddings, device):
    """Look up pre-computed T5 embeddings for a batch of labels."""
    prompt_embeds = torch.stack([
        precomputed_embeddings[label.item()] for label in labels
    ]).to(device)
    return prompt_embeds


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

    print("=" * 60)
    print("PixArt Alpha LDM Training for Mammography (Proper T5 Conditioning)")
    print("=" * 60)
    print(f"Data path: {args.data_path}")
    print(f"Output dir: {args.output_dir}")
    print(f"Image size: {args.image_size}")
    print(f"Pretrained model: {args.pretrained_model}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size} (effective: {args.batch_size * args.gradient_accumulation_steps})")
    print(f"Scale factor: {args.scale_factor}")
    print(f"Mixed precision: {args.mixed_precision}")
    print(f"T5 max seq length: {T5_MAX_LENGTH}")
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

    # --- Load T5 text encoder and pre-compute embeddings ---
    print("\nLoading T5 tokenizer + text encoder...")
    print(f"  Tokenizer: {args.tokenizer_name} (T5TokenizerFast)")
    try:
        tokenizer = T5TokenizerFast.from_pretrained(args.tokenizer_name)
    except Exception as e:
        raise RuntimeError(
            "Failed to load T5 tokenizer. Install: pip install sentencepiece\n"
            f"Original error: {e}"
        ) from e
    text_encoder = T5EncoderModel.from_pretrained(
        args.pretrained_model, subfolder="text_encoder", torch_dtype=weight_dtype
    ).to(device)
    text_encoder.requires_grad_(False)

    precomputed_embeddings = precompute_class_embeddings(
        tokenizer, text_encoder, CLASS_PROMPTS, device, weight_dtype
    )

    del text_encoder
    torch.cuda.empty_cache()
    print("T5 encoder unloaded (embeddings pre-computed)")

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
    print("\nLoading pretrained VAE (sd-vae-ft-mse)...")
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse", torch_dtype=torch.float32,
    )
    vae.requires_grad_(False)
    vae = vae.to(device)

    vae_scale_factor = vae.config.scaling_factor
    scale_factor = args.scale_factor if args.scale_factor is not None else vae_scale_factor
    print(f"VAE loaded (fp32). Scale_factor: {scale_factor}")

    # --- Load PixArt Transformer ---
    print(f"\nLoading PixArt Transformer from {args.pretrained_model}...")
    transformer = PixArtTransformer2DModel.from_pretrained(
        args.pretrained_model, subfolder="transformer", torch_dtype=torch.float32,
    )

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
        print("Gradient checkpointing enabled")

    caption_channels = getattr(transformer.config, 'caption_channels', 4096)
    print(f"Transformer caption_channels: {caption_channels}")

    num_params = sum(p.numel() for p in transformer.parameters())
    trainable_params_count = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    print(f"Transformer parameters: {num_params:,} ({num_params / 1e9:.2f}B)")
    print(f"Trainable parameters: {trainable_params_count:,}")

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=args.num_train_timesteps,
        beta_schedule="scaled_linear",
        prediction_type="epsilon",
    )

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.learning_rate,
        betas=(0.9, 0.999), weight_decay=0.01,
    )

    num_update_steps = len(dataloader) * args.epochs // args.gradient_accumulation_steps
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps,
        num_training_steps=num_update_steps,
    )

    transformer, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, dataloader, lr_scheduler
    )

    start_epoch = 0
    if args.resume_from:
        print(f"\nResuming from {args.resume_from}")
        accelerator.load_state(args.resume_from)
        start_epoch = int(Path(args.resume_from).name.split('_')[-1])

    print("\n" + "=" * 60)
    print("Starting PixArt training with proper T5 conditioning...")
    print("=" * 60)

    global_step = 0
    for epoch in range(start_epoch, args.epochs):
        transformer.train()
        epoch_loss = 0.0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for batch_idx, (images, labels) in enumerate(progress_bar):
            with accelerator.accumulate(transformer):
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

                encoder_hidden_states = get_batch_embeddings(
                    labels, precomputed_embeddings, device
                )

                model_output = transformer(
                    hidden_states=noisy_latents,
                    timestep=timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    return_dict=False,
                )[0]

                if model_output.shape[1] != noise.shape[1]:
                    if model_output.shape[1] == noise.shape[1] * 2:
                        model_output = model_output[:, :noise.shape[1], ...]
                    else:
                        raise ValueError(
                            f"Unexpected PixArt output channels: {model_output.shape[1]} "
                            f"vs noise channels: {noise.shape[1]}"
                        )

                if args.snr_gamma is not None:
                    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)
                    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod[timesteps])
                    sqrt_one_minus = torch.sqrt(1.0 - alphas_cumprod[timesteps])
                    snr = (sqrt_alphas_cumprod / sqrt_one_minus) ** 2
                    mse_loss_weights = (
                        torch.stack([snr, args.snr_gamma * torch.ones_like(timesteps)], dim=0)
                        .max(dim=0)[0] / snr
                    )
                    loss = F.mse_loss(model_output, noise, reduction='none')
                    loss = loss.mean(dim=list(range(1, len(loss.shape))))
                    loss = (loss * mse_loss_weights).mean()
                else:
                    loss = F.mse_loss(model_output, noise)

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, args.clip_grad_norm)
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

            unwrapped_transformer = accelerator.unwrap_model(transformer)
            torch.save(
                {'transformer': unwrapped_transformer.state_dict()},
                output_dir / f"model_epoch_{epoch + 1}.pt"
            )

    print("\nSaving final model...")
    unwrapped_transformer = accelerator.unwrap_model(transformer)
    torch.save(
        {'transformer': unwrapped_transformer.state_dict()},
        output_dir / "model_final.pt"
    )

    training_info = {
        'epochs': args.epochs,
        'final_loss': avg_loss,
        'image_size': args.image_size,
        'num_classes': args.num_classes,
        'class_names': dataset.classes,
        'class_prompts': CLASS_PROMPTS,
        'pretrained_model': args.pretrained_model,
        'tokenizer_name': args.tokenizer_name,
        'scale_factor': scale_factor,
        'caption_channels': caption_channels,
        't5_max_length': T5_MAX_LENGTH,
        'vae_model': 'stabilityai/sd-vae-ft-mse',
        'architecture': 'PixArt-Alpha-DiT-T5Cond',
        'conditioning': 't5_text_encoder',
        'scheduler': 'DDPM',
        'timestamp': datetime.now().isoformat(),
    }
    with open(output_dir / "training_info.json", 'w') as f:
        json.dump(training_info, f, indent=2)

    print("\n" + "=" * 60)
    print("PixArt Alpha Training completed!")
    print(f"Model saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
