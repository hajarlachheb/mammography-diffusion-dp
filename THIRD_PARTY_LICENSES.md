# Third-party licenses

**What this repository distributes:**
- Our code, under Apache-2.0 (`LICENSE`, `NOTICE`).
- Vendored third-party code: the mammo_dp conditional DCGAN (`generation/mcgan_clean/vendor/gan_compare`, Apache-2.0).
- The CC-NET weights (linked from `generation/README.md`), a derivative of Stable Diffusion 2.1-base under CreativeML
  Open RAIL++-M.
- No datasets or images.

## Code this work builds on

| Project | License | Relationship | What is in this repository |
|---|---|---|---|
| [RichardObi/mammo_dp](https://github.com/RichardObi/mammo_dp) | Apache-2.0 (LICENSE file, verified 2026-10-27) | Reference study. Its classifier recipe and reference head are re-implemented in the classifier trainers | `gan_compare` DCGAN code at commit `20caed79` (vendored for the clean MC-GAN); MCGAN file names and hashes in `legacy/` |
| [RichardObi/ccnet](https://github.com/RichardObi/ccnet) | Apache-2.0 (LICENSE file, verified 2026-10-27) | CC-NET training approach | One adapted class (`Stage1Wrapper`) in `generation/ccnet/*.py` and in `legacy/src/.../generation/`; all carry a modification notice; attribution in `NOTICE` |

**Copied-code check (2026-10-27).** A line-level comparison of the `legacy/` generation scripts against every Python
file of ccnet found one adapted class, `Stage1Wrapper`, and otherwise only short generic lines (longest identical
block: 6 lines). The executed scripts in `generation/ccnet/` contain the same `Stage1Wrapper` class and carry the same
notice. ccnet's files have no copyright headers to retain.

## Python dependencies (installed by the user, not redistributed)

| Package | License |
|---|---|
| PyTorch, torchvision | BSD-3-Clause |
| Opacus | Apache-2.0 |
| NumPy, SciPy, scikit-learn | BSD-3-Clause |
| matplotlib | Matplotlib License (PSF-style) |
| Pillow | MIT-CMU (HPND) |
| PyYAML | MIT |
| diffusers, transformers, accelerate | Apache-2.0 |
| pytorch-fid | Apache-2.0 |
| frd-score | Apache-2.0 (package metadata, verified) |
| PyTorch-FWD | Apache-2.0 (check the version you install) |
| pytest | MIT |

## Model weights

| Weights | Obtained via | Terms |
|---|---|---|
| **CC-NET (ours)** | link in `generation/README.md` | CreativeML Open RAIL++-M, inherited from Stable Diffusion 2.1; its use restrictions apply to the weights and their outputs |
| Stable Diffusion 2.1-base, repository `Manojb/stable-diffusion-2-1-base` (CC-NET initialisation) | Hugging Face | CreativeML Open RAIL++-M. A third-party upload carrying Stability AI's SD 2.1-base model card; identity with `stabilityai/stable-diffusion-2-1-base` is not established (checked 2026-10-27). Kept because the reported generator was initialised from it |
| SDXL base 1.0, PixArt-α XL-2-512 (comparison pools) | Hugging Face | CreativeML Open RAIL++-M (SDXL); PixArt-α model license |
| Swin-T ImageNet-1k (`Swin_T_Weights.IMAGENET1K_V1`) | torchvision | ImageNet terms restrict use to non-commercial research and education |
| DINOv3 ViT-S/16 (LVD-1689M) | Meta | DINOv3 License |
| DINOv2 ViT-L/14, RAD-DINO ViT-B/14 (image distances) | Hugging Face / torch hub | Their respective model licenses |
| InceptionV3 FID weights `pt_inception-2015-12-05` | pytorch-fid | Apache-2.0 |
| FRDv1 feature extractor | frd-score / PyRadiomics | BSD-3-Clause |

## Data

CBIS-DDSM (TCIA, CC BY 3.0 plus the TCIA Data Usage Policy), BCDR (on request from the BCDR team) and VinDr-Mammo
(PhysioNet credentialed access) are not redistributed and are not covered by this repository's license. See
`experiments/README.md`, section 01.
