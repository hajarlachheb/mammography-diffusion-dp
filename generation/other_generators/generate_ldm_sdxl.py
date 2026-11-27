#!/usr/bin/env python3
# Later version of the generator code: the script that produced the paper's pool was edited after
# generation and is not recoverable (see generation/README.md). Paths replaced by $MDP_* placeholders.
# sha256 of this server copy: 5c6ecd74efbae8f500490902aa522d316003156e3bacd25425b674fe8dfdf2bd
"""
Generate synthetic images using SDXL LDM with proper dual CLIP text conditioning.

Usage:
    python src/generation/generate_ldm_sdxl.py \
        --model_path models/ldm_sdxl_mammography/model_final.pt \
        --output_dir data/synthetic_ldm_sdxl \
        --num_samples_per_class 1500 \
        --num_inference_steps 50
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
    UNet2DConditionModel,
    DDPMScheduler,
    DDIMScheduler,
)
from transformers import CLIPTextModel, CLIPTextModelWithProjection, AutoTokenizer

try:
    from peft import LoraConfig, get_peft_model
    _PEFT_AVAILABLE = True
except Exception:
    _PEFT_AVAILABLE = False


CLASS_PROMPTS = {
    0: "a grayscale mammogram showing a malignant breast mass",
    1: "a grayscale mammogram showing a benign breast mass",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic images with SDXL LDM")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained SDXL checkpoint (model_final.pt)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--pretrained_model", type=str,
                        default="stabilityai/stable-diffusion-xl-base-1.0")

    parser.add_argument("--num_samples_per_class", type=int, default=1500)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Diffusion batch size (use 1 on 24GB GPUs to avoid OOM)")

    parser.add_argument("--vae_decode_chunk", type=int, default=1,
                        help="Max latents per VAE decode forward (1 = lowest VRAM at decode)")

    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--scale_factor", type=float, default=None)
    parser.add_argument("--scheduler", type=str, default="ddim",
                        choices=["ddpm", "ddim"])

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def encode_prompt_sdxl(tokenizers, text_encoders, prompt, device):
    """Encode a single prompt through both SDXL CLIP text encoders."""
    prompt_embeds_list = []

    for tokenizer, text_encoder in zip(tokenizers, text_encoders):
        text_inputs = tokenizer(
            [prompt], padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        )
        with torch.no_grad():
            outputs = text_encoder(
                text_inputs.input_ids.to(device),
                output_hidden_states=True, return_dict=False,
            )
        pooled_output = outputs[0]
        hidden_states = outputs[-1][-2]
        prompt_embeds_list.append(hidden_states)

    prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)
    pooled_prompt_embeds = pooled_output.view(1, -1)
    return prompt_embeds, pooled_prompt_embeds


def load_training_info(model_path):
    model_dir = Path(model_path).parent
    training_info_path = model_dir / "training_info.json"
    if training_info_path.exists():
        with open(training_info_path, "r") as f:
            return json.load(f)
    return {}


def load_scale_factor(model_path, fallback_scale):
    training_info = load_training_info(model_path)
    sf = training_info.get("scale_factor")
    if sf is not None:
        return sf
    return fallback_scale


def generate_samples(unet, vae, scheduler, prompt_embeds, pooled_prompt_embeds,
                     time_ids, num_samples, batch_size, num_inference_steps,
                     device, scale_factor, latent_size, latent_channels=4,
                     vae_decode_chunk=1):
    unet.eval()
    vae.eval()
    samples = []
    num_batches = (num_samples + batch_size - 1) // batch_size
    n_generated = 0

    with torch.no_grad():
        for _ in tqdm(range(num_batches), desc="Generating"):
            current_bs = min(batch_size, num_samples - n_generated)

            latents = torch.randn(
                (current_bs, latent_channels, latent_size, latent_size),
                device=device,
            )

            batch_prompt_embeds = prompt_embeds.expand(current_bs, -1, -1)
            batch_pooled = pooled_prompt_embeds.expand(current_bs, -1)
            batch_time_ids = time_ids.expand(current_bs, -1)

            added_cond_kwargs = {
                "text_embeds": batch_pooled,
                "time_ids": batch_time_ids,
            }

            scheduler.set_timesteps(num_inference_steps)

            for t in scheduler.timesteps:
                noise_pred = unet(
                    sample=latents,
                    timestep=t,
                    encoder_hidden_states=batch_prompt_embeds,
                    added_cond_kwargs=added_cond_kwargs,
                    return_dict=False,
                )[0]
                latents = scheduler.step(noise_pred, t, latents).prev_sample

            latents_scaled = latents / scale_factor
            vdc = max(1, int(vae_decode_chunk))
            if latents_scaled.shape[0] <= vdc:
                images = vae.decode(latents_scaled.float()).sample
            else:
                parts = []
                for i in range(0, latents_scaled.shape[0], vdc):
                    chunk = latents_scaled[i : i + vdc]
                    parts.append(vae.decode(chunk.float()).sample)
                images = torch.cat(parts, dim=0)

            if images.shape[1] == 3:
                images = images.mean(dim=1, keepdim=True)

            images = (images + 1.0) / 2.0
            images = torch.clamp(images, 0.0, 1.0)
            # Keep tensors on CPU so VRAM does not grow over thousands of images (OOM).
            samples.append(images.detach().cpu())
            n_generated += images.shape[0]
            del latents, latents_scaled, images
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return torch.cat(samples, dim=0)[:num_samples]


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    training_info = load_training_info(args.model_path)
    pretrained_model = training_info.get("pretrained_model", args.pretrained_model)

    print("=" * 60)
    print("SDXL LDM Synthetic Image Generation (Text Conditioned)")
    print("=" * 60)
    print(f"Output: {args.output_dir}")
    print(f"Samples per class: {args.num_samples_per_class}")
    print(f"Inference steps: {args.num_inference_steps}")
    print("=" * 60)

    # Load text encoders for prompt encoding
    print("\nLoading SDXL text encoders...")
    tokenizer_one = AutoTokenizer.from_pretrained(
        pretrained_model, subfolder="tokenizer", use_fast=False)
    tokenizer_two = AutoTokenizer.from_pretrained(
        pretrained_model, subfolder="tokenizer_2", use_fast=False)
    text_encoder_one = CLIPTextModel.from_pretrained(
        pretrained_model, subfolder="text_encoder", torch_dtype=torch.float32).to(device)
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
        pretrained_model, subfolder="text_encoder_2", torch_dtype=torch.float32).to(device)

    text_encoder_one.eval()
    text_encoder_two.eval()

    tokenizers = [tokenizer_one, tokenizer_two]
    text_encoders = [text_encoder_one, text_encoder_two]

    class_embeddings = {}
    for class_idx, prompt in CLASS_PROMPTS.items():
        pe, ppe = encode_prompt_sdxl(tokenizers, text_encoders, prompt, device)
        class_embeddings[class_idx] = (pe, ppe)
        print(f"  Class {class_idx}: \"{prompt}\" -> embeds {pe.shape}, pooled {ppe.shape}")

    del text_encoder_one, text_encoder_two, text_encoders
    torch.cuda.empty_cache()
    print("Text encoders unloaded")

    # Load VAE
    print("\nLoading SDXL VAE...")
    vae = AutoencoderKL.from_pretrained(
        pretrained_model, subfolder="vae", torch_dtype=torch.float32,
    ).to(device)
    vae.eval()

    # Load UNet
    print("\nLoading SDXL UNet...")
    unet = UNet2DConditionModel.from_pretrained(
        pretrained_model, subfolder="unet", torch_dtype=torch.float32,
    )

    print("\nLoading trained weights...")
    checkpoint = torch.load(
        args.model_path, map_location=device, weights_only=False
    )

    has_lora = (
        training_info.get("use_lora", False)
        or "lora_state_dict" in checkpoint
        or any("lora_" in k.lower() or k.startswith("base_model.")
               for k in checkpoint.get("unet", {}).keys())
    )

    if has_lora:
        if not _PEFT_AVAILABLE:
            raise RuntimeError("peft is required for LoRA. Install: pip install peft")
        lora_rank = training_info.get("lora_rank", 32) or 32
        lora_alpha = training_info.get("lora_alpha", 64) or 64
        lora_config = LoraConfig(
            r=lora_rank, lora_alpha=lora_alpha,
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
            lora_dropout=0.0,
        )
        unet = get_peft_model(unet, lora_config)
        lora_state = checkpoint.get("lora_state_dict", checkpoint.get("unet", {}))
        unet.load_state_dict(lora_state, strict=False)
        print(f"LoRA weights loaded (rank={lora_rank})")
    else:
        unet.load_state_dict(checkpoint["unet"])
        print("Full UNet weights loaded")

    unet = unet.to(device)
    unet.eval()

    scale_factor = load_scale_factor(args.model_path, args.scale_factor) or vae.config.scaling_factor
    print(f"Using scale_factor: {scale_factor}")

    if args.scheduler == "ddim":
        scheduler = DDIMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear")
    else:
        scheduler = DDPMScheduler(
            num_train_timesteps=1000, beta_schedule="scaled_linear",
            prediction_type="epsilon",
        )

    latent_size = args.image_size // 8
    image_size = args.image_size
    time_ids = torch.tensor(
        [image_size, image_size, 0, 0, image_size, image_size],
        dtype=torch.float32, device=device,
    ).unsqueeze(0)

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

        pe, ppe = class_embeddings[class_label]

        class_samples = generate_samples(
            unet, vae, scheduler,
            prompt_embeds=pe,
            pooled_prompt_embeds=ppe,
            time_ids=time_ids,
            num_samples=args.num_samples_per_class,
            batch_size=args.batch_size,
            num_inference_steps=args.num_inference_steps,
            device=device,
            scale_factor=scale_factor,
            latent_size=latent_size,
            vae_decode_chunk=args.vae_decode_chunk,
        )
        print(f"\nSaving {class_name} samples...")
        for i, img in enumerate(tqdm(class_samples)):
            save_image(img, class_dir / f"syn_sdxl_{class_name}_{i:04d}.png")

    generation_info = {
        "model_path": args.model_path,
        "output_dir": str(output_dir),
        "num_samples_per_class": args.num_samples_per_class,
        "num_inference_steps": args.num_inference_steps,
        "image_size": args.image_size,
        "scale_factor": scale_factor,
        "scheduler": args.scheduler,
        "class_prompts": CLASS_PROMPTS,
        "conditioning": "dual_clip_text_encoders",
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
