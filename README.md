# Understanding the Utility of Synthetic Images for Breast Mass Classification under Differential Privacy

Code, CC-NET generator and aggregate results for our MIDL 2027 submission (citation will be added after review).

We fine-tuned a diffusion model (**CC-NET**, from Stable Diffusion 2.1-base) to generate benign and malignant breast-mass
patches from CBIS-DDSM. We then trained classifier heads with DP-SGD on frozen Swin-T and DINOv3 backbones, in three
ways:
- **Real**: real patches only;
- **Mixed**: real + 3,000 CC-NET patches;
- **Pretrain**: non-private pretraining on CC-NET patches, then private fine-tuning on real patches.

We ran this at ε ∈ {0.1, 1, 6, 60}, tested on CBIS-DDSM and on BCDR as an external set, and compared CC-NET with four
other synthetic pools and with real VinDr-Mammo crops.

## Repository layout

```
generation/        CC-NET (training, sampling, weights), clean MC-GAN, SDXL / PixArt-α / MedFusion
classification/    DP-SGD training and evaluation for Swin-T and DINOv3, statistics, figure scripts
experiments/       one folder per paper section: the aggregate results and the scripts that produced them
figures/           paper figures (PDF) and the numbers behind them
legacy/            an earlier protocol (learning rate 1e-5, Swin-T only); not the paper's results
```

**Start with [`experiments/README.md`](experiments/README.md).** It maps each table, figure and number in the paper
to its result file and code.

| Paper section | Folder |
|---|---|
| Data and preprocessing | [`experiments/01_data`](experiments/01_data) |
| CC-NET and the other generators | [`generation`](generation) |
| Generated patches and image distances (Table 1) | [`experiments/02_image_distances`](experiments/02_image_distances) |
| Augmentation across privacy budgets | [`experiments/03_privacy_budgets`](experiments/03_privacy_budgets) |
| Synthetic pretraining | [`experiments/04_synthetic_pretraining`](experiments/04_synthetic_pretraining) |
| Alternative sources (other synthetic pools, VinDr-Mammo) | [`experiments/05_alternative_sources`](experiments/05_alternative_sources) |
| Training settings and controls (Table 2), multiplicity | [`experiments/06_controls_and_statistics`](experiments/06_controls_and_statistics) |
| Synthetic share and δ | [`experiments/07_synthetic_share_and_delta`](experiments/07_synthetic_share_and_delta) |
| Nearest-neighbour check | [`experiments/08_nearest_neighbour`](experiments/08_nearest_neighbour) |

## What is included

| Included | Not included |
|---|---|
| All code that produced the paper's numbers | Images: CBIS-DDSM, BCDR, VinDr-Mammo (obtain them from their providers) |
| CC-NET weights on [Hugging Face](https://huggingface.co/QamarHajar/ccnet-cbis-ddsm) (gated; see [`generation/README.md`](generation/README.md#weights)) | Synthetic image pools |
| Aggregate result tables and figure data | Per-image predictions, patient or image IDs |
| Hashes of every executed script | Classifier checkpoints, DINOv3 features, MC-GAN / SDXL / PixArt / MedFusion weights |

## Setup

```bash
git clone https://github.com/hajarlachheb/mammography-diffusion-dp.git
cd mammography-diffusion-dp
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                 # torch 2.5.1, opacus 1.5.4, as used for all runs
pip install diffusers==0.30.3 transformers==4.45.2 accelerate==1.0.1   # for generation/
pip install pytorch-fid==0.3.0 frd-score==1.0.1                       # for image distances
```

Then:
1. Get the data ([`experiments/01_data`](experiments/01_data/)).
2. Point the `MDP_*` environment variables at it ([`classification/README.md`](classification/README.md#paths)).
3. Generate a CC-NET pool, or download the weights and sample one ([`generation/README.md`](generation/README.md)).
4. Run the classifiers ([`classification/README.md`](classification/README.md#run-order)).

We trained Swin-T on one NVIDIA L40S GPU (about 37 min per pretraining seed and 17–19 min per fine-tuning seed).
DINOv3 pretraining on cached features took under a minute on four CPU threads.

## What the privacy guarantee covers

- **Covered:** DP-SGD with patch-level accounting for one classifier-head training run. Adjacent datasets differ by
  one real training patch, with the backbone, the synthetic pool, the starting head and the configuration held fixed.
- **Not covered:**
  - choices among runs and learning rates;
  - the validation patches;
  - the CC-NET generator and the synthetic pretraining step, which saw the same patients **without DP**;
  - patient-level privacy for patients with several patches.
- **No end-to-end guarantee:** there is no DP guarantee for the full pipeline from patients to classifier.
- **Not for deployment as is:** the runs use Opacus `secure_mode=False` to match our experiments. A deployed private
  model would need retraining in secure mode.

## License

Code: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). CC-NET weights: CreativeML Open RAIL++-M, inherited
from Stable Diffusion 2.1. Third-party code and models: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
DINOv3 is used under the DINOv3 License.

This work builds on Osuala et al. (2024), [mammo_dp](https://github.com/RichardObi/mammo_dp) and
[ccnet](https://github.com/RichardObi/ccnet).
