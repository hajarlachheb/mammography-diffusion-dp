# Third-party licenses

**What this repository does and does not distribute:**
- It distributes original code under Apache-2.0 (`LICENSE`, `NOTICE`).
- It does **not** vendor or copy third-party source files.
- It does **not** distribute model weights, datasets or images.

## Code this work builds on

| Project | License | Relationship | What is in this repository |
|---|---|---|---|
| [RichardObi/mammo_dp](https://github.com/RichardObi/mammo_dp) | Apache-2.0 (LICENSE file, verified 2026-10-27) | Reference study. Its classifier recipe and reference head are re-implemented in `train_classifier.py` | No copied files. MCGAN file names and hashes only (`configs/experiments/mcgan_pool_name_mapping.csv`) |
| [RichardObi/ccnet](https://github.com/RichardObi/ccnet) | Apache-2.0 (LICENSE file, verified 2026-10-27) | CC-NET training approach followed by `src/mammo_diffusion_dp/generation/` | One adapted class (`Stage1Wrapper`) in both generation scripts, which carry a modification notice; attribution in `NOTICE` |

**Copied-code check (done 2026-10-27).** A line-level comparison of both generation scripts against every Python file
of ccnet found:
- one adapted class, `Stage1Wrapper`;
- otherwise only short generic lines (longest identical block: 6 lines).

ccnet's files carry no copyright headers. Apache-2.0 obligations are met by `LICENSE`, `NOTICE` and the per-file
modification notices. Both upstream projects are Apache-2.0, compatible with this repository's Apache-2.0 license.

## Python dependencies (installed by the user, not redistributed)

| Package | License |
|---|---|
| PyTorch, torchvision | BSD-3-Clause |
| Opacus | Apache-2.0 |
| NumPy, SciPy | BSD-3-Clause |
| scikit-learn | BSD-3-Clause |
| matplotlib | Matplotlib License (PSF-style) |
| Pillow | MIT-CMU (HPND) |
| PyYAML | MIT |
| diffusers, transformers, accelerate (optional) | Apache-2.0 |
| pytorch-fid (optional) | Apache-2.0 |
| frd-score (optional) | Apache-2.0 (package metadata, verified) |
| pytest (dev) | MIT |

**Compatibility shim.** `fid_imagenet.py` contains a small shim that adapts pytorch-fid's call to `scipy.linalg.sqrtm`
to newer SciPy. It wraps, and does not copy, pytorch-fid code.

## Model weights downloaded at run time (not redistributed)

| Weights | Obtained via | Terms |
|---|---|---|
| Swin-T ImageNet-1k (`Swin_T_Weights.IMAGENET1K_V1`) | torchvision | torchvision model weights. Trained on ImageNet, whose terms restrict use to non-commercial research and education |
| Stable Diffusion 2.1-base (CC-NET initialisation), repository `Manojb/stable-diffusion-2-1-base` | Hugging Face | CreativeML Open RAIL++-M (declared on the repository; use restrictions apply). **Provenance:** a third-party upload under the `Manojb` namespace. It carries Stability AI's original SD 2.1-base model card, but nothing on the page establishes that its weights are identical to `stabilityai/stable-diffusion-2-1-base` (checked 2026-10-27). The reported generator was initialised from this upload, so it is kept for reproducibility. Users substituting the official weights should expect possibly different results |
| InceptionV3 FID weights `pt_inception-2015-12-05` | pytorch-fid | Distributed with pytorch-fid (Apache-2.0); originally from TensorFlow (Apache-2.0) |
| FRDv1 feature extractor | frd-score / PyRadiomics | BSD-3-Clause (PyRadiomics) |

## Data

The datasets are not covered by this repository's license; see `DATA_REDISTRIBUTION_AUDIT.md`.
