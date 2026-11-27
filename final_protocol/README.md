# Final protocol (manuscript results)

This folder holds the code and aggregate results behind the final manuscript. It extends the historical protocol
documented in the repository root in five ways:

| | Historical protocol (repository root) | Final protocol (this folder) |
|---|---|---|
| Learning rate | 1e-5 | **1e-3, shared by all arms** |
| Backbones | Swin-T | **Swin-T and DINOv3 ViT-S/16** (both frozen, trainable MLP head) |
| ε | 1, 6, 60 | **0.1**, 1, 6, 60 |
| Seeds | 42–44 | **42–51** at ε = 0.1 and 1; 42–44 at ε = 6 and 60 |
| Routes | Real-only, Real+CC-NET | Real-only, Real+CC-NET, **CC-NET pretraining → private fine-tuning** |
| Controls | M1 (matched schedule, ε = 6) | Matched schedule (ε = 0.1, 1, 6), shuffled synthetic labels and Real+VinDr filler (ε = 0.1), VinDr pretraining (ε = 0.1, 1) |

Everything else is unchanged:
- Opacus 1.5.4 with `make_private_with_epsilon`, the RDP accountant, Poisson sampling and `secure_mode=False`.
- C = 1, δ = 10⁻⁴, 300 epochs, logical batch 128.
- Checkpoint selection takes the maximum validation AUPRC (benign as positive) among epochs whose running ε lies in
  [0.75, 1.05]·ε.

## Layout

```
final_protocol/
  scripts/        all code in one folder (scripts import each other)
  results/        aggregate result tables (no images, no patient or image identifiers)
  figures/        manuscript / rebuttal figures (vector PDF) + the numbers behind them
  PROVENANCE_HASHES.json   sha256 of each script as executed vs. as published here
```

| Script | Role |
|---|---|
| `train_swin.py` | DP-SGD training of the Swin-T head on image folders |
| `train_dino.py` | DP-SGD training of the DINOv3 head on pre-extracted features (`--arm real / realsyn / synonly / cperm`) |
| `accepted_evaluator.py`, `accepted_swin.py`, `accepted_dino.py` | Test-set evaluation of the selected checkpoint |
| `dinov3_extract_features.py` | Frozen DINOv3 ViT-S/16 (LVD-1689M) CLS features with H/V-flip views |
| `eps01_study.py` | Main driver: arms × ε × learning rate × seeds, ε-gated selection, learning-rate decision lock, reproduction gates |
| `synpre_ext.py` | Non-private CC-NET-only head (stage 1 of the pretraining route) and its seed extension |
| `r2_driver.py` | Controls at ε = 0.1: matched schedule, shuffled labels, Real+VinDr; DINOv3 ε = 1 seeds 45–51; VinDr-pretrain ε = 1 |
| `q345_driver.py` | Pretraining route at ε = 1 (10 seeds) and the VinDr-pretrain baseline |
| `make_permuted_pool.py` | Shuffled-label pool (labels permuted within the synthetic pool, 1,480 changed) |
| `R3a_make_vindr_filler.py`, `build_vindr_dino_features.py` | 3,000 real VinDr-Mammo mass crops (images and DINOv3 features) |
| `rc_stats.py`, `rc_stats_fast.py` | AUROC / AUPRC (sklearn-equivalent), paired patient-cluster bootstrap |
| `r2_analyze.py` | Summary tables and all paired contrasts (`R2_SUMMARY.csv`, `R2_CONTRASTS.csv`) |
| `item11_multiplicity.py` | Holm and Bonferroni correction over the 28 pre-defined contrasts (B = 10,000) |
| `item13_14.py` | Gradient-to-noise ratio (Swin-T); DINOv3 learning-rate 1e-3 vs 1e-2 at ε = 0.1 |
| `item05_achieved_eps.py` | Achieved ε of the full run and of the selected checkpoint |
| `q4_memorisation.py`, `q4_ssim_followup.py`, `item15_nn_table.py` | Nearest-neighbour memorisation check (DINOv3 cosine, 1 − SSIM) |
| `r3_analyze.py` | Difference-in-differences, VinDr-pretrain absolute results, BCDR sub-cohort, learning rate at ε = 6 / 60, fine-tuning gain |
| `fig16_v2.py`, `fig_pipeline_v2.py`, `fig_lr_gain_v2.py`, `fig_ft_gain.py`, `item18_share_figure.py` | Figures |

## Paths

All locations come from environment variables, which are read in `scripts/mdp_paths.py`. Any variable you leave
unset defaults to a sub-folder of `$MDP_ROOT` (by default `./mdp_workspace` next to the repository).

| Variable | Contents |
|---|---|
| `MDP_DATA` | `cbis-ddsm/{val,test}`, `bcdr/test`, `clean_richard_stage1_v1/{real_train,realsyn_train}` (built as in the repository root), `bcdr_raw/BCDR` |
| `MDP_PUBLIC_DATA` | `VinDr-mammo/` (PhysioNet download) |
| `MDP_PRIVATE` | Locally built pools: `MIDL_REVIEWER_CONTROLS_20261109/data/{cperm_train,synonly_train}` |
| `MDP_RESULTS` | Run outputs of the final protocol |
| `MDP_LEGACY_RESULTS` | Historical runs (learning rate 1e-5) and the DINOv3 feature file (`MIDL_DINOV3_LAMBDA_v1/features/`) |
| `MDP_WORKSPACE` | Driver state: `analysis/<study>/{logs,checks,decisions,results,figures}` |
| `MDP_DINOV3_HOME` | Official DINOv3 code (`dinov3_repo/`) and `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` |
| `MDP_PYTHON` | Interpreter used to launch training (default: the current one) |

## Run order

```bash
export MDP_ROOT=/path/to/workspace      # or set the individual MDP_* variables
cd final_protocol/scripts
python dinov3_extract_features.py                         # DINOv3 features (GPU)
python make_permuted_pool.py $MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/data/cperm_train perm_manifest.csv
python R3a_make_vindr_filler.py
python build_vindr_dino_features.py <out_features.pt> cuda
python eps01_study.py                                     # main grid: ε = 0.1 learning-rate decision + 10 seeds
python synpre_ext.py swin; python synpre_ext.py dino      # pretraining route, seeds 45-51 (stage-1 heads for 42-44
                                                          # come from the historical launcher, SynOnlyNP runs)
python q345_driver.py swin; python q345_driver.py dino    # ε = 1 pretraining (10 seeds), VinDr pretraining
python r2_driver.py swin;  python r2_driver.py dino       # ε = 0.1 controls, DINOv3 ε = 1 seeds 45-51
python r2_analyze.py && python item11_multiplicity.py && python item13_14.py && python item05_achieved_eps.py
python r3_analyze.py
python fig16_v2.py && python fig_pipeline_v2.py && python fig_lr_gain_v2.py && python fig_ft_gain.py
```

`results/RUN_PROVENANCE.csv` is the index of the ε = 1, 6 and 60 seed 42–44 runs. Those runs were produced by the
historical launcher (`scripts/run_experiment.py` in the repository root, with `--learning_rate 0.001`). Its paths use
`$MDP_*` tokens that `mdp_paths.expand()` resolves.

## What is checked, and the limits

- **Driver checks.** Before training, the drivers verify the sha256 of each trainer against `FREEZE` in
  `eps01_study.py`. They then reproduce an accepted ε = 1 seed-42 run (DINOv3 bit-identical; Swin-T tolerance 0)
  before launching new runs.
- **Path rewriting.** Publishing changed only path lines (see `PROVENANCE_HASHES.json`, which lists executed and
  published hashes). The `FREEZE` entries were updated to the published hashes.
- **Feature hash.** The `features` hash in `FREEZE` is the feature file we used. Re-extracted features may differ
  slightly across GPUs or driver versions. If so, either use our features (available on request) or update that hash.
- **Reproduction check.** On the original server, the published analysis scripts (`r2_analyze.py`,
  `item11_multiplicity.py`, `item13_14.py`, `item05_achieved_eps.py`, `r3_analyze.py`) were re-run on the stored
  predictions. They reproduced the shipped result tables exactly.
- **Driver dependencies.** The drivers are research drivers. Their reproduction gates refer to earlier run folders
  under `$MDP_RESULTS` / `$MDP_LEGACY_RESULTS`. For a fresh start, run the historical protocol first or remove the
  gate step.
- **Checkpoint loading.** To keep the scripts identical to the executed versions (apart from paths), they load
  checkpoints and feature files with `torch.load(..., weights_only=False)`, which unpickles arbitrary objects. Only
  load files you produced yourself or fully trust. The root package (`src/`) uses `weights_only=True`.
- **Not distributed.** No images, features, checkpoints, per-image predictions, label permutations or patient /
  image identifiers are included (dataset terms). The memorisation and BCDR sub-cohort analyses therefore need the
  datasets locally.
