#!/usr/bin/env python3
# Later version of the generator code: the script that produced the paper's pool was edited after
# generation and is not recoverable (see generation/README.md). Paths replaced by $MDP_* placeholders.
# sha256 of this server copy: ab2a192545324b466c380bbaf1910193327f7808378aa8d2708fc1325f410ae0
"""
Generate synthetic images using PixArt Alpha LDM with proper T5 text conditioning.

Usage:
    python src/generation/generate_ldm_pixart.py \
        --model_path models/ldm_pixart_mammography/model_final.pt \
        --output_dir data/synthetic_ldm_pixart \
        --num_samples_per_class 1500 \
        --num_inference_steps 100
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

import torch
from torchvision.utils import save_image
from tqdm import tqdm
from diffusers import (
    AutoencoderKL,
    PixArtTransformer2DModel,
    DDPMScheduler,
    DDIMScheduler,
)
from transformers import T5EncoderModel, T5TokenizerFast


CLASS_PROMPTS = {
    0: "a grayscale mammogram showing a malignant breast mass",
    1: "a grayscale mammogram showing a benign breast mass",
}

T5_MAX_LENGTH = 120


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic images with PixArt LDM")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained PixArt checkpoint (model_final.pt)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--pretrained_model", type=str,
                        default="PixArt-alpha/PixArt-XL-2-512x512")
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="T5 tokenizer id (default: from training_info.json or google/t5-v1_1-xxl)",
    )

    parser.add_argument("--num_samples_per_class", type=int, default=1500)
    parser.add_argument("--num_inference_steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)

    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--scale_factor", type=float, default=None)
    parser.add_argument("--scheduler", type=str, default="ddpm",
                        choices=["ddpm", "ddim"])

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def encode_prompt_t5(tokenizer, text_encoder, prompt, device, max_length=T5_MAX_LENGTH):
    """Encode a single prompt through T5 text encoder."""
    text_inputs = tokenizer(
        [prompt], padding="max_length", max_length=max_length,
        truncation=True, return_tensors="pt",
    )
    with torch.no_grad():
        encoder_output = text_encoder(
            text_inputs.input_ids.to(device),
            attention_mask=text_inputs.attention_mask.to(device),
        )
    return encoder_output.last_hidden_state


def load_training_info(model_path):
    model_dir = Path(model_path).parent
    training_info_path = model_dir / "training_info.json"
    if training_info_path.exists():
        with open(training_info_path, "r") as f:
            return json.load(f)
    return {}


def load_scale_factor(model_path, fallback_scale, default_scale=0.1):
    training_info = load_training_info(model_path)
    sf = training_info.get("scale_factor")
    if sf is not None:
        return sf
    return fallback_scale if fallback_scale is not None else default_scale


def generate_samples(transformer, vae, scheduler, prompt_embeds,
                     num_samples, batch_size, num_inference_steps, device,
                     scale_factor, latent_size, latent_channels=4):
    transformer.eval()
    vae.eval()
    samples = []
    num_batches = (num_samples + batch_size - 1) // batch_size

    with torch.no_grad():
        for _ in tqdm(range(num_batches), desc="Generating"):
            current_bs = min(batch_size, num_samples - len(samples))

            latents = torch.randn(
                (current_bs, latent_channels, latent_size, latent_size),
                device=device,
            )

            batch_prompt_embeds = prompt_embeds.expand(current_bs, -1, -1)

            scheduler.set_timesteps(num_inference_steps, device=device)

            for t in scheduler.timesteps:
                t_batch = torch.full(
                    (current_bs,), t.item() if torch.is_tensor(t) else int(t),
                    device=device, dtype=torch.long,
                )
                model_output = transformer(
                    hidden_states=latents,
                    timestep=t_batch,
                    encoder_hidden_states=batch_prompt_embeds,
                    return_dict=False,
                )[0]

                if model_output.shape[1] != latents.shape[1]:
                    if model_output.shape[1] == latents.shape[1] * 2:
                        model_output = model_output[:, :latents.shape[1], ...]
                    else:
                        raise ValueError(
                            f"Unexpected output channels: {model_output.shape[1]}"
                        )

                latents = scheduler.step(model_output, t, latents).prev_sample

            latents_scaled = latents / scale_factor
            with torch.cuda.amp.autocast(enabled=False):
                images = vae.decode(latents_scaled.float()).sample

            if images.shape[1] == 3:
                images = images.mean(dim=1, keepdim=True)

            images = (images + 1.0) / 2.0
            images = torch.clamp(images, 0.0, 1.0)
            samples.append(images)

    return torch.cat(samples, dim=0)[:num_samples]


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    training_info = load_training_info(args.model_path)
    pretrained_model = training_info.get("pretrained_model", args.pretrained_model)
    tokenizer_name = (
        args.tokenizer_name
        or training_info.get("tokenizer_name")
        or "google/t5-v1_1-xxl"
    )

    print("=" * 60)
    print("PixArt LDM Synthetic Image Generation (T5 Text Conditioned)")
    print("=" * 60)
    print(f"Output: {args.output_dir}")
    print(f"Samples per class: {args.num_samples_per_class}")
    print(f"Inference steps: {args.num_inference_steps}")
    print("=" * 60)

    # Load T5 tokenizer + encoder (match training; avoid AutoTokenizer/tiktoken hub bugs)
    print("\nLoading T5 tokenizer + text encoder...")
    print(f"  Tokenizer: {tokenizer_name} (T5TokenizerFast)")
    tokenizer = T5TokenizerFast.from_pretrained(tokenizer_name)
    text_encoder = T5EncoderModel.from_pretrained(
        pretrained_model, subfolder="text_encoder", torch_dtype=torch.float32,
    ).to(device)
    text_encoder.eval()

    max_length = training_info.get("t5_max_length", T5_MAX_LENGTH)
    class_embeddings = {}
    for class_idx, prompt in CLASS_PROMPTS.items():
        pe = encode_prompt_t5(tokenizer, text_encoder, prompt, device, max_length)
        class_embeddings[class_idx] = pe
        print(f"  Class {class_idx}: \"{prompt}\" -> {pe.shape}")

    del text_encoder
    torch.cuda.empty_cache()
    print("T5 encoder unloaded")

    # Load VAE
    vae_model = training_info.get("vae_model", "stabilityai/sd-vae-ft-mse")
    print(f"\nLoading VAE ({vae_model})...")
    vae = AutoencoderKL.from_pretrained(
        vae_model, torch_dtype=torch.float32,
    ).to(device)
    vae.eval()

    # Load PixArt transformer
    print(f"\nLoading PixArt transformer from {pretrained_model}...")
    transformer = PixArtTransformer2DModel.from_pretrained(
        pretrained_model, subfolder="transformer", torch_dtype=torch.float32,
    )

    print("\nLoading trained weights...")
    checkpoint = torch.load(
        args.model_path, map_location=device, weights_only=False
    )
    transformer.load_state_dict(checkpoint["transformer"])
    transformer = transformer.to(device)
    transformer.eval()
    print("PixArt transformer loaded")

    scale_factor = load_scale_factor(args.model_path, args.scale_factor)
    print(f"Using scale_factor: {scale_factor}")

    if args.scheduler == "ddim":
        scheduler = DDIMScheduler(
            num_train_timesteps=1000, beta_schedule="scaled_linear",
            clip_sample=False,
        )
    else:
        scheduler = DDPMScheduler(
            num_train_timesteps=1000, beta_schedule="scaled_linear",
            prediction_type="epsilon",
        )

    latent_size = args.image_size // 8

    output_dir = Path(args.output_dir)
    benign_dir = output_dir / "is_benign_true"
    malignant_dir = output_dir / "is_benign_false"
    benign_dir.mkdir(parents=True, exist_ok=True)
    malignant_dir.mkdir(parents=True, exist_ok=True)

    for class_label, class_name, class_dir in [
        (0, "malignant", malignant_dir),
        (1, "benign", benign_dir),
    ]:
        print(f"\n{'=' * 60}")
        print(f"Generating {args.num_samples_per_class} {class_name} samples (class {class_label})...")
        print(f"Prompt: \"{CLASS_PROMPTS[class_label]}\"")
        print(f"{'=' * 60}")

        pe = class_embeddings[class_label]

        class_samples = generate_samples(
            transformer, vae, scheduler,
            prompt_embeds=pe,
            num_samples=args.num_samples_per_class,
            batch_size=args.batch_size,
            num_inference_steps=args.num_inference_steps,
            device=device,
            scale_factor=scale_factor,
            latent_size=latent_size,
        )
        print(f"\nSaving {class_name} samples...")
        for i, img in enumerate(tqdm(class_samples)):
            save_image(img, class_dir / f"syn_pixart_{class_name}_{i:04d}.png")

    generation_info = {
        "model_path": args.model_path,
        "output_dir": str(output_dir),
        "num_samples_per_class": args.num_samples_per_class,
        "num_inference_steps": args.num_inference_steps,
        "image_size": args.image_size,
        "scale_factor": scale_factor,
        "scheduler": args.scheduler,
        "tokenizer_name": tokenizer_name,
        "class_prompts": CLASS_PROMPTS,
        "conditioning": "t5_text_encoder",
        "tokenizer_name": tokenizer_name,
        "timestamp": datetime.now().isoformat(),
    }
    with open(output_dir / "generation_info.json", "w") as f:
        json.dump(generation_info, f, indent=2)

    print("\n" + "=" * 60)
    print("Generation completed!")
    print(f"Benign: {benign_dir} ({args.num_samples_per_class} images)")
    print(f"Malignant: {malignant_dir} ({args.num_samples_per_class} images)")
    print(f"Total: {2 * args.num_samples_per_class} synthetic images")
    print("=" * 60)


if __name__ == "__main__":
    main()
