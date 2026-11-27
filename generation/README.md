# Generators

| Folder | Generator | Used in the paper for |
|---|---|---|
| [`ccnet/`](ccnet/) | **CC-NET**: Stable Diffusion 2.1-base U-Net fine-tuned with a benign/malignant class embedding | the 3,000-patch pool used in every Mixed and Pretrain run |
| [`mcgan_clean/`](mcgan_clean/) | **Clean MC-GAN**: the mammo_dp conditional DCGAN, retrained from scratch | image-distance table and the downstream pool comparison |
| [`other_generators/`](other_generators/) | SDXL, PixArt-α and MedFusion fine-tunes | image-distance table and the downstream pool comparison |

No synthetic images are distributed. All generators were trained on the 1,104 CBIS-DDSM training patches **without
differential privacy**, so their outputs may reveal information about those patients (see the main README).

## CC-NET

### Training (as run for the paper)

[`ccnet/train_ccnet.py`](ccnet/train_ccnet.py) is the script that trained the paper's model. Only a license header
was added; the executed sha256 is in its header. The logged command was:

```bash
python generation/ccnet/train_ccnet.py \
    --data_path data/cbis-ddsm/train \
    --output_dir models/ldm_ccnet_mammography \
    --source_model Manojb/stable-diffusion-2-1-base \
    --image_size 256 --n_epochs 25 --batch_size 4 --gradient_accumulation_steps 64 \
    --base_lr 1e-4 --mixed_precision fp16 --scale_factor 0.1 --seed 2
```

- `--data_path` holds `is_benign_true/` and `is_benign_false/` with the 1,104 training patches.
- The frozen VAE encodes grayscale patches repeated to three channels. The text encoder is not used: an
  `nn.Embedding(2, cross_attention_dim)` provides the cross-attention input.
- The checkpoint with the lowest mean training loss (epoch 22, loss 0.1068) is saved as `diffusion_best_model.pth`.

### Sampling the 3,000-patch pool

```bash
python generation/ccnet/generate_ccnet.py \
    --model_path <weights file> \
    --output_dir data/synthetic_ldm_ccnet \
    --num_samples_per_class 1500 --num_inference_steps 50 --scheduler ddim \
    --scale_factor 0.1 --batch_size 1 --seed 42
```

Pass `--scale_factor 0.1` explicitly. Without it, the script reads `training_info.json` next to the weights or falls
back to an automatic value that does not match training. A replay of two images on the original GPU reproduced the
pixels to within one grey level, but not byte for byte.

### Weights

| | |
|---|---|
| Download | <https://huggingface.co/QamarHajar/ccnet-cbis-ddsm> (gated: accept the terms to download) |
| File | `ccnet_cbis_ddsm_epoch22_unet.pt`, 3,463,893,379 bytes, sha256 `a255e932f3f7fff8c21e7bb16fcc5160f645343aacfcdc6fa9375b6dcaa9784a`, created with [`ccnet/export_release_weights.py`](ccnet/export_release_weights.py) |
| Contents | state dict of the class-conditioned U-Net (U-Net + class embedding). No VAE, no text encoder, no optimizer state. Loads with `torch.load(..., weights_only=True)` |
| Base model | `Manojb/stable-diffusion-2-1-base` (VAE and U-Net initialisation). It is a third-party upload of SD 2.1-base; see `THIRD_PARTY_LICENSES.md` |
| Source checkpoint | `diffusion_best_model.pth`, epoch 22, 10,391,879,409 bytes, sha256 `822f9f205d99ee146bfbe7204a8449ce0f8a97a5b2f12cecc7953e3260d5d6d6` ([metadata](ccnet/checkpoint_metadata.json)) |
| Training data | 1,104 CBIS-DDSM mass patches (579 benign, 525 malignant) from 578 patients |
| License | CreativeML Open RAIL++-M, inherited from Stable Diffusion 2.1. Its use restrictions apply to these weights and to anything generated with them |

**Intended use.** Research on synthetic data for breast-mass classification. The model is not a medical device and
its images are not for diagnosis.

**Privacy.** The model was trained **without differential privacy** on patient images. The paper's nearest-neighbour
check found 5.2% of the pool closer in pixel distance to a training patch than the threshold, and gives no formal
guarantee. Do not treat the model or its outputs as anonymised data.

**Provenance.** The training configuration is verified from the original log, the recovered source and the
checkpoint metadata. That this checkpoint produced the paper's pool is strongly supported but not proven: no
record binds a sampling run to the checkpoint digest.

## Clean MC-GAN

The conditional DCGAN from [mammo_dp](https://github.com/RichardObi/mammo_dp) (commit `20caed79`, vendored in
[`mcgan_clean/vendor/gan_compare`](mcgan_clean/vendor/gan_compare)), retrained from scratch:
- 1,400 epochs on the same 1,104 training patches (578 patients), seed 42;
- 3,000 patches sampled (1,500 per class) with seed 20261114.

[`mcgan_clean/generator_stage.py`](mcgan_clean/generator_stage.py) runs training (`train`) and sampling (`generate`).
[`mcgan_clean/pipeline.py`](mcgan_clean/pipeline.py) then trains the downstream classifiers. The JSON files record
the protocol, the checkpoint hash (`9de66cd0…`) and the pool. The weights are not distributed.

This is **not** the MC-GAN pool released with mammo_dp. The Discussion's exploratory synthetic-only screen used that
older released pool (see `experiments/05_alternative_sources`).

## SDXL, PixArt-α, MedFusion

We fine-tuned these in-house on the same training patches (January–February 2026):

| Generator | Base model | Recorded settings |
|---|---|---|
| SDXL | `stabilityai/stable-diffusion-xl-base-1.0` | LoRA rank 8, 192 px, 25 epochs, seed 2; 200 DDPM sampling steps |
| PixArt-α | `PixArt-alpha/PixArt-XL-2-512x512` | 200 DDPM sampling steps, latent scale 0.18215 |
| MedFusion | SD 2.1-base | LoRA rank 32; no sampling record survives |

The scripts in [`other_generators/`](other_generators/) are the closest surviving versions. They were edited after
the pools were generated, and the exact executed versions **are not recoverable**. That is why the paper describes
these as available fixed pools, not a controlled comparison of architectures. No weights are distributed.
