# DP classifiers

All classifier code for the paper lives in this one folder, because the scripts import each other. Both backbones
(Swin-T and DINOv3 ViT-S/16) stay frozen; only a two-layer head is trained with DP-SGD.

## Protocol

- Opacus 1.5.4, `make_private_with_epsilon`, RDP accountant, Poisson sampling, `secure_mode=False`.
- C = 1, δ = 10⁻⁴, 300 epochs, logical batch 128, AdamW, weight decay 10⁻⁸, label smoothing 0.1.
- ε ∈ {0.1, 1, 6, 60}; learning rate 10⁻³ for all routes unless stated.
- Checkpoint: maximum validation AUPRC (benign as positive) among epochs whose running ε lies in [0.75, 1.05]·ε.
- Routes: **Real** (1,104 real patches), **Mixed** (+ 3,000 CC-NET patches), **Pretrain** (non-private head on the
  3,000 synthetic patches, then DP fine-tuning on real patches).

## Scripts

| Script | Role |
|---|---|
| `train_swin.py` | DP-SGD training of the Swin-T head on image folders |
| `train_dino.py` | DP-SGD training of the DINOv3 head on pre-extracted features (`--arm real / realsyn / synonly / cperm`) |
| `accepted_evaluator.py`, `accepted_swin.py`, `accepted_dino.py` | Test-set evaluation of the selected checkpoint |
| `dinov3_extract_features.py` | Frozen DINOv3 ViT-S/16 (LVD-1689M) CLS features with H/V-flip views |
| `eps01_study.py` | ε = 0.1 driver: routes × learning rate × seeds, ε-gated selection, learning-rate lock, reproduction gates |
| `synpre_ext.py` | Non-private CC-NET head (stage 1 of Pretrain) and its seed extension |
| `q345_driver.py` | Pretrain at ε = 1 (10 seeds) and the VinDr-pretraining baseline |
| `r2_driver.py` | ε = 0.1 controls (matched schedule, shuffled labels, Real+VinDr); DINOv3 ε = 1 seeds 45–51 |
| `make_permuted_pool.py` | Shuffled-label pool (labels permuted within the synthetic pool; 1,480 changed) |
| `R3a_make_vindr_filler.py`, `build_vindr_dino_features.py` | 3,000 VinDr-Mammo mass crops (images and DINOv3 features) |
| `rc_stats.py`, `rc_stats_fast.py` | AUROC / AUPRC and the paired patient-cluster bootstrap |
| `r2_analyze.py` | Summary tables and paired contrasts |
| `item11_multiplicity.py` | Holm and Bonferroni over the 28 pre-defined contrasts (B = 10,000) |
| `item13_14.py` | Gradient-to-noise ratio; DINOv3 learning rate 10⁻³ vs 10⁻² at ε = 0.1 |
| `item05_achieved_eps.py` | Achieved ε of the full run and of the selected checkpoint |
| `q4_memorisation.py`, `q4_ssim_followup.py`, `item15_nn_table.py` | Nearest-neighbour check (DINOv3 cosine, 1 − SSIM) |
| `r3_analyze.py` | Difference-in-differences, VinDr pretraining, BCDR sub-cohort, fine-tuning gain |
| `fig16_v2.py`, `fig_pipeline_v2.py`, `fig_lr_gain_v2.py`, `fig_ft_gain.py`, `item18_share_figure.py` | Figures (written to `../figures/`) |
| `mdp_paths.py` | All data and output locations (see below) |

[`trainer_variants/`](trainer_variants/) holds three other versions of the Swin-T trainer, which some experiments ran
with:
- `train_classifier_reference.py`: the ε = 6, learning-rate-10⁻⁵ runs and the 10⁻⁵ synthetic-share arm;
- `train_classifier_instrumented.py`: the ε = 1 and 6 controls (checkpoint re-selection, gradient-to-noise logging)
  and the 10⁻³ synthetic-share arm;
- `train_classifier_generator_downstream.py`: the five-pool comparison.

Each file's header records its executed sha256.

## Paths

Every location comes from an environment variable read in `mdp_paths.py`. Unset variables default to sub-folders of
`$MDP_ROOT`, which defaults to `./mdp_workspace` in the repository.

| Variable | Contents |
|---|---|
| `MDP_DATA` | `cbis-ddsm/{val,test}`, `bcdr/test`, `clean_richard_stage1_v1/{real_train,realsyn_train}` (see `experiments/01_data`), `bcdr_raw/BCDR` |
| `MDP_PUBLIC_DATA` | `VinDr-mammo/` (PhysioNet download) |
| `MDP_PRIVATE` | Locally built pools: `MIDL_REVIEWER_CONTROLS_20261109/data/{cperm_train,synonly_train}` |
| `MDP_RESULTS` | Run outputs |
| `MDP_LEGACY_RESULTS` | Earlier runs and the DINOv3 feature file (`MIDL_DINOV3_LAMBDA_v1/features/`) |
| `MDP_WORKSPACE` | Driver state: `analysis/<study>/{logs,checks,decisions,results,figures}` |
| `MDP_DINOV3_HOME` | Official DINOv3 code (`dinov3_repo/`) and `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` |
| `MDP_PYTHON` | Interpreter used to launch training (default: the current one) |

## Run order

```bash
export MDP_ROOT=/path/to/workspace       # or set the individual MDP_* variables
cd classification
python dinov3_extract_features.py                          # DINOv3 features (GPU)
python make_permuted_pool.py $MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/data/cperm_train perm_manifest.csv
python R3a_make_vindr_filler.py
python build_vindr_dino_features.py <out_features.pt> cuda
python eps01_study.py                                      # ε = 0.1: learning-rate decision + 10 seeds
python synpre_ext.py swin; python synpre_ext.py dino       # Pretrain stage 1, seeds 45-51
python q345_driver.py swin; python q345_driver.py dino     # ε = 1 Pretrain (10 seeds), VinDr pretraining
python r2_driver.py swin;  python r2_driver.py dino        # ε = 0.1 controls, DINOv3 ε = 1 seeds 45-51
python r2_analyze.py && python item11_multiplicity.py && python item13_14.py && python item05_achieved_eps.py
python r3_analyze.py                                       # writes to ../results/
python fig16_v2.py && python fig_pipeline_v2.py && python fig_lr_gain_v2.py && python fig_ft_gain.py
```

The ε = 1, 6 and 60 runs for seeds 42–44 were launched by the scripts in `experiments/03_privacy_budgets/code`.
`RUN_PROVENANCE.csv` indexes those runs with `$MDP_*` path tokens that `mdp_paths.expand()` resolves.

## Checks and limits

- **Hash freeze.** Before training, the drivers check the sha256 of each trainer against `FREEZE` in `eps01_study.py`,
  then reproduce an accepted ε = 1 seed-42 run (DINOv3 bit-identical; Swin-T tolerance 0) before launching new runs.
- **Path changes only.** Publishing changed only path lines. `PROVENANCE_HASHES.json` lists the executed and
  published sha256 of each script.
- **Features.** The `features` hash in `FREEZE` is our feature file. Re-extracted features can differ slightly across
  GPUs or drivers; if so, update that hash.
- **Reproduction.** On the original server, the analysis scripts reproduced the shipped result tables exactly from the
  stored predictions.
- **Driver dependencies.** The reproduction gates refer to earlier run folders under `$MDP_RESULTS` and
  `$MDP_LEGACY_RESULTS`. For a fresh start, remove the gate step.
- **Checkpoint loading.** To stay identical to the executed versions, these scripts load files with
  `torch.load(..., weights_only=False)`, which unpickles arbitrary objects. Only load files you produced or trust.
