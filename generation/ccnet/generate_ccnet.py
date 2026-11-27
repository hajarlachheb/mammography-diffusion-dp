#!/usr/bin/env python3
# Modified for public release (Apache-2.0 section 4(b)). Stage1Wrapper is adapted from
# https://github.com/RichardObi/ccnet (src/python/training/train_aekl.py, train_controlnet.py; Apache-2.0).
# This is the script that produced the paper's CC-NET model and pool; only this header was added.
# Executed sha256 (before this header): 67b039e813fd15643772b97bdeba1fff8bcc69e01a7929ac4e8e207314730121
"""
Generate synthetic images using ccnet-style LDM (pretrained UNet fine-tuned).

Based on Richard's ccnet approach with SD 2.1-base pretrained models.

Usage:
    python src/generation/generate_ldm_ccnet.py \
        --model_path models/ldm_ccnet_mammography/diffusion_best_model.pth \
        --output_dir data/synthetic_ldm_ccnet \
        --source_model Manojb/stable-diffusion-2-1-base \
        --num_samples_per_class 1500 \
        --num_inference_steps 50
"""

import argparse
import json
from pathlib import Path
from tqdm import tqdm
import torch
from torchvision.utils import save_image
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
    DDIMScheduler,
)
from PIL import Image
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description='Generate synthetic images with ccnet LDM')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for generated images')
    parser.add_argument('--source_model', type=str, default='Manojb/stable-diffusion-2-1-base',
                       help='Source model for VAE and UNet config')
    
    parser.add_argument('--num_samples_per_class', type=int, default=1500,
                       help='Number of samples to generate per class')
    parser.add_argument('--num_inference_steps', type=int, default=50,
                       help='Number of denoising steps')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for generation')
    parser.add_argument('--guidance_scale', type=float, default=1.0,
                       help='Guidance scale (1.0 = no guidance)')
    
    parser.add_argument('--scale_factor', type=float, default=None,
                       help='Scale factor. If None, loads from training_info.json')
    parser.add_argument('--scheduler', type=str, default='ddim',
                       choices=['ddpm', 'ddim'],
                       help='Scheduler type')
    
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'])
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


class Stage1Wrapper(torch.nn.Module):
    """Wrapper for VAE to handle grayscale -> RGB conversion."""
    
    def __init__(self, model, stack_input_to_rgb=False):
        super().__init__()
        self.model = model
        self.stack_input_to_rgb = stack_input_to_rgb
    
    def decode(self, z):
        """Decode latents to images."""
        # Decode from latent space
        images = self.model.decode(z).sample
        return images


class ClassConditionedUNet(torch.nn.Module):
    """Wrapper to adapt UNet2DConditionModel for class conditioning."""
    
    def __init__(self, unet, num_classes=2):
        super().__init__()
        self.unet = unet
        self.num_classes = num_classes
        
        # Create class embeddings
        cross_attention_dim = getattr(unet.config, 'cross_attention_dim', 768)
        self.class_embedding = torch.nn.Embedding(num_classes, cross_attention_dim)
    
    def forward(self, sample, timestep, class_labels=None, encoder_hidden_states=None):
        if class_labels is not None:
            class_emb = self.class_embedding(class_labels)
            encoder_hidden_states = class_emb.unsqueeze(1)
        
        return self.unet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
        ).sample


def generate_samples(model, vae, scheduler, class_label, num_samples, batch_size,
                     num_inference_steps, device, scale_factor, guidance_scale=1.0,
                     latent_size=32, latent_channels=4):
    """Generate samples for a given class."""
    model.eval()
    vae.eval()
    
    samples = []
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for i in tqdm(range(num_batches), desc=f"Generating class {class_label}"):
            current_batch_size = min(batch_size, num_samples - len(samples))
            
            # Initialize latents with noise
            latents = torch.randn(
                (current_batch_size, latent_channels, latent_size, latent_size),
                device=device
            )
            
            # Create class labels
            class_labels = torch.full(
                (current_batch_size,), class_label, dtype=torch.long, device=device
            )
            
            # Denoising loop
            scheduler.set_timesteps(num_inference_steps)
            
            for t in scheduler.timesteps:
                # Expand latents for classifier-free guidance if needed
                latent_model_input = latents
                
                # Predict noise
                noise_pred = model(
                    sample=latent_model_input,
                    timestep=t,
                    class_labels=class_labels,
                )
                
                # Compute previous noisy sample
                latents = scheduler.step(noise_pred, t, latents).prev_sample
            
            # Scale latents before decoding
            latents_scaled = latents / scale_factor
            
            # Decode to image space
            images = vae.decode(latents_scaled.float()).sample
            
            # Convert from RGB to grayscale (take first channel or average)
            if images.shape[1] == 3:
                images = images.mean(dim=1, keepdim=True)
            
            # Denormalize from [-1, 1] to [0, 1]
            images = (images + 1.0) / 2.0
            images = torch.clamp(images, 0.0, 1.0)
            
            samples.append(images)
    
    return torch.cat(samples, dim=0)[:num_samples]


def main():
    args = parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    device = torch.device(args.device)
    
    print("=" * 60)
    print("ccnet LDM Synthetic Image Generation")
    print("=" * 60)
    print(f"Output: {args.output_dir}")
    print(f"Samples per class: {args.num_samples_per_class}")
    print(f"Inference steps: {args.num_inference_steps}")
    print("=" * 60)
    
    # Load VAE
    print("\nLoading VAE...")
    vae = AutoencoderKL.from_pretrained(args.source_model, subfolder="vae")
    vae = vae.to(device)
    vae.eval()
    print("VAE loaded (fp32 for precision consistency)")
    
    # Load scale factor
    scale_factor = args.scale_factor
    if scale_factor is None:
        model_dir = Path(args.model_path).parent
        training_info_path = model_dir / "training_info.json"
        if training_info_path.exists():
            with open(training_info_path, 'r') as f:
                training_info = json.load(f)
                scale_factor = training_info.get('scale_factor', vae.config.scaling_factor)
            print(f"Loaded scale_factor from training_info.json: {scale_factor}")
        else:
            # Auto-calculate from VAE config
            if hasattr(vae.config, 'block_out_channels') and vae.config.block_out_channels is not None:
                len_block_out_channels = len(vae.config.block_out_channels)
            else:
                len_block_out_channels = 4
            scale_factor = 2 ** (len_block_out_channels - 1)
            print(f"Auto-calculated scale_factor: {scale_factor}")
    else:
        print(f"Using provided scale_factor: {scale_factor}")
    
    # Load UNet
    print("\nLoading pretrained UNet...")
    unet = UNet2DConditionModel.from_pretrained(args.source_model, subfolder="unet")
    
    # Wrap for class conditioning
    model = ClassConditionedUNet(unet, num_classes=2)
    
    # Load trained weights
    print("Loading trained UNet weights...")
    checkpoint = torch.load(args.model_path, map_location=device)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    print("UNet loaded")
    
    # Load scheduler
    if args.scheduler == 'ddim':
        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_schedule="scaled_linear",
        )
    else:
        scheduler = DDPMScheduler(
            num_train_timesteps=1000,
            beta_schedule="scaled_linear",
        )
    
    # Create output directories
    output_dir = Path(args.output_dir)
    benign_dir = output_dir / "is_benign_true"
    malignant_dir = output_dir / "is_benign_false"
    benign_dir.mkdir(parents=True, exist_ok=True)
    malignant_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate samples
    print("\n" + "=" * 60)
    print("Generating MALIGNANT samples (class 0)...")
    print("=" * 60)
    
    malignant_samples = generate_samples(
        model, vae, scheduler,
        class_label=0,  # Malignant
        num_samples=args.num_samples_per_class,
        batch_size=args.batch_size,
        num_inference_steps=args.num_inference_steps,
        device=device,
        scale_factor=scale_factor,
        guidance_scale=args.guidance_scale,
    )
    
    print(f"\nSaving malignant samples...")
    for i, img in enumerate(tqdm(malignant_samples)):
        save_path = malignant_dir / f"syn_ldm_malignant_{i:04d}.png"
        save_image(img, save_path)
    
    print("\n" + "=" * 60)
    print("Generating BENIGN samples (class 1)...")
    print("=" * 60)
    
    benign_samples = generate_samples(
        model, vae, scheduler,
        class_label=1,  # Benign
        num_samples=args.num_samples_per_class,
        batch_size=args.batch_size,
        num_inference_steps=args.num_inference_steps,
        device=device,
        scale_factor=scale_factor,
        guidance_scale=args.guidance_scale,
    )
    
    print(f"\nSaving benign samples...")
    for i, img in enumerate(tqdm(benign_samples)):
        save_path = benign_dir / f"syn_ldm_benign_{i:04d}.png"
        save_image(img, save_path)
    
    print("\n" + "=" * 60)
    print("Generation completed!")
    print("=" * 60)
    print(f"Benign samples: {benign_dir} ({args.num_samples_per_class} images)")
    print(f"Malignant samples: {malignant_dir} ({args.num_samples_per_class} images)")
    print(f"Total: {2 * args.num_samples_per_class} synthetic images")
    print("=" * 60)


if __name__ == "__main__":
    main()

