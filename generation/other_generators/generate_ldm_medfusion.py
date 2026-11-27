#!/usr/bin/env python3
# Later version of the generator code: the script that produced the paper's pool was edited after
# generation and is not recoverable (see generation/README.md). Paths replaced by $MDP_* placeholders.
# sha256 of this server copy: 9104b691644267c035a351c7d7c4ac32ede1decc5464b977f891e430367a2393
"""
Generate synthetic mammography images using the NATIVE MedFusion pipeline.

Loads a trained MedFusion DiffusionPipeline checkpoint (which contains
the UNet, noise scheduler, and latent embedder/VAE) and generates
class-conditioned images using the built-in sample() method.

Architecture used:
- VAE: Custom MedFusion VAE (emb_channels=8)
- UNet: MedFusion UNet (in_ch=8, out_ch=8)
- Conditioning: LabelEmbedder (emb_dim=1024)
- Sampling: Reverse diffusion with optional DDIM + classifier-free guidance

Usage:
    python src/generation/generate_ldm_medfusion.py \
        --checkpoint models/ldm_medfusion_mammography/last.ckpt \
        --output_dir data/synthetic_ldm_medfusion \
        --num_samples_per_class 1500 \
        --steps 150 \
        --guidance_scale 8.0
"""

import sys
import math
import argparse
from pathlib import Path
from datetime import datetime
import json

import torch
from torchvision import utils

medfusion_path = str(Path(__file__).parent.parent.parent / "medfusion")
if medfusion_path not in sys.path:
    sys.path.insert(0, medfusion_path)

from medical_diffusion.models.pipelines import DiffusionPipeline


def parse_args():
    parser = argparse.ArgumentParser(description='Generate mammography images with native MedFusion')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained MedFusion diffusion checkpoint (.ckpt)')
    parser.add_argument('--output_dir', type=str, default='data/synthetic_ldm_medfusion')
    parser.add_argument('--num_samples_per_class', type=int, default=1500)
    parser.add_argument('--steps', type=int, default=150,
                        help='Number of diffusion steps')
    parser.add_argument('--use_ddim', action='store_true',
                        help='Use DDIM sampling (faster, potentially less quality)')
    parser.add_argument('--guidance_scale', type=float, default=8.0,
                        help='Classifier-free guidance scale')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    path_out = Path(args.output_dir)
    path_out.mkdir(parents=True, exist_ok=True)

    path_benign = path_out / 'is_benign_true'
    path_malignant = path_out / 'is_benign_false'
    path_benign.mkdir(parents=True, exist_ok=True)
    path_malignant.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print("=" * 60)
    print("MedFusion Image Generation (Native Pipeline)")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output dir: {args.output_dir}")
    print(f"Samples per class: {args.num_samples_per_class}")
    print(f"Steps: {args.steps}")
    print(f"DDIM: {args.use_ddim}")
    print(f"Guidance scale: {args.guidance_scale}")
    print(f"Device: {device}")
    print("=" * 60)

    # Load the full MedFusion pipeline from checkpoint
    print(f"\nLoading MedFusion pipeline from checkpoint...")

    original_torch_load = torch.load
    def patched_torch_load(*a, **kw):
        kw.setdefault('weights_only', False)
        return original_torch_load(*a, **kw)
    torch.load = patched_torch_load

    try:
        pipeline = DiffusionPipeline.load_from_checkpoint(args.checkpoint)
    finally:
        torch.load = original_torch_load

    pipeline.to(device)
    pipeline.eval()
    print("Pipeline loaded successfully!")

    # VAE emb_channels=8, spatial downsampling = 2^3 -> latent = 256/8 = 32
    latent_shape = (8, 32, 32)

    for class_label, class_name, class_path in [
        (0, 'benign', path_benign),
        (1, 'malignant', path_malignant)
    ]:
        print(f"\n{'=' * 60}")
        print(f"Generating {args.num_samples_per_class} {class_name} samples...")
        print(f"{'=' * 60}")

        torch.manual_seed(args.seed)
        condition = torch.tensor(
            [class_label] * args.num_samples_per_class, device=device
        )

        all_results = []
        num_batches = math.ceil(args.num_samples_per_class / args.batch_size)

        for batch_idx in range(num_batches):
            start_idx = batch_idx * args.batch_size
            end_idx = min(start_idx + args.batch_size, args.num_samples_per_class)
            batch_size = end_idx - start_idx
            if batch_size == 0:
                break

            batch_condition = condition[start_idx:end_idx]

            print(f"  Batch {batch_idx + 1}/{num_batches} ({batch_size} samples)...")

            with torch.no_grad():
                results = pipeline.sample(
                    batch_size,
                    latent_shape,
                    guidance_scale=args.guidance_scale,
                    condition=batch_condition,
                    un_cond=None,
                    steps=args.steps,
                    use_ddim=args.use_ddim
                )

            results = (results + 1) / 2
            results = results.clamp(0, 1)
            all_results.append(results)

        all_results = torch.cat(all_results, dim=0)

        print(f"  Saving {len(all_results)} images...")
        for i in range(len(all_results)):
            utils.save_image(
                all_results[i],
                class_path / f'syn_medfusion_{class_name}_{i:04d}.png',
                normalize=False
            )

        print(f"  Saved {len(all_results)} {class_name} images to {class_path}")

    generation_info = {
        "checkpoint": args.checkpoint,
        "output_dir": str(path_out),
        "num_samples_per_class": args.num_samples_per_class,
        "steps": args.steps,
        "use_ddim": args.use_ddim,
        "guidance_scale": args.guidance_scale,
        "architecture": "MedFusion-Native",
        "vae_emb_channels": 8,
        "latent_shape": list(latent_shape),
        "timestamp": datetime.now().isoformat(),
    }
    with open(path_out / "generation_info.json", "w") as f:
        json.dump(generation_info, f, indent=2)

    print("\n" + "=" * 60)
    print("GENERATION COMPLETE!")
    print("=" * 60)
    print(f"Generated {args.num_samples_per_class * 2} total images")
    print(f"  - Benign: {path_benign}")
    print(f"  - Malignant: {path_malignant}")
    print("=" * 60)
