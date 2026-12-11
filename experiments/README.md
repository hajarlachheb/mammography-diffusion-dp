# Experiments, by paper section

Each folder follows one part of the paper:
- `results/` holds the aggregate tables behind the reported numbers. They have no images, no per-image predictions
  and no patient or image identifiers.
- `code/` holds the launchers and analysis scripts that produced them. The training itself runs through
  [`../classification`](../classification).

**About `code/` files.** These are the scripts **as executed** on our server, kept so that every number can be traced
to the code that made it. Only the absolute server paths were changed, to `$MDP_*` placeholders (`$MDP_DATA`,
`$MDP_RESULTS`, `$MDP_WORKSPACE`, `$MDP_PRIVATE`, `$MDP_MODELS`, `$MDP_PYTHON`, …; see
[`../classification/README.md`](../classification/README.md#paths)). They are records rather than turnkey tools: set
those locations, or edit the path constants at the top of a script, before running it. Each file's header gives the
sha256 of the executed original; [`EXECUTED_HASHES.json`](EXECUTED_HASHES.json) lists them all.

Seeds: ten seeds (42–51) at ε = 0.1 and 1, three (42–44) at ε = 6 and 60, except where stated.

---

## 01 · Data (paper §2.1)

| Paper item | Result | Code |
|---|---|---|
| CBIS-DDSM splits: 1,104 / 192 / 402 patches from 578 / 102 / 212 patients | `results/CURRENT_SPLIT_COUNTS.csv` | `code/verify_splits.py` |
| No patient, file-hash or pixel overlap between splits | `results/CURRENT_SPLIT_OVERLAP.csv` | `code/verify_splits.py`, `code/cohort_independence.py` |
| Training folders `real_train` (1,104) and `realsyn_train` (1,104 + 3,000 CC-NET) | – | `code/build_training_folders.py` |
| BCDR external test set (1,106 patches; 394 groups, 127 metadata-matched) | `06_controls_and_statistics/results/R3_ITEM08_BCDR127_COUNTS.csv` | grouping in `classification/rc_stats.py`, `r2_analyze.py` |
| VinDr-Mammo crops (3,000; BI-RADS 3 vs 4–5 proxy labels) | – | `classification/R3a_make_vindr_filler.py` |

**Getting the data.** We do not redistribute images.
- **CBIS-DDSM** patch splits: from [mammo_dp](https://github.com/RichardObi/mammo_dp) (`dataset16062024/`), built from
  [TCIA CBIS-DDSM](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY) (CC BY 3.0). Please cite Lee et al., *Scientific
  Data* 2017.
- **BCDR**: request access from the BCDR team and follow its terms.
- **VinDr-Mammo**: from PhysioNet, under its credentialed-access terms.

This release has no script that builds the `bcdr/test` folder. mammo_dp's `dataset16062024/` has a BCDR patch folder
with the expected layout.

## 02 · Image distances (paper §3.1, Table 1 and appendix)

| Paper item | Result | Code |
|---|---|---|
| Table 1: FID, FRDv1, FWD (Haar L3, 128 px), FD on DINOv2-L/14, DINOv3-S/16, RAD-DINO-B/14; 20 draws × 400 images | `results/TABLE_IMAGE_DISTANCES.csv` (per-draw values in `results/per_draw/`) | FID / FRDv1: `code/fid_frd_diffusion_pools.py`, `code/fid_frd_finalize.py`, `code/fid_frd_clean_mcgan.py` (with `C1_fid_imagenet.py`, `C2_frd_v1.py`). DINOv3 and RAD-DINO: `code/extended/`. DINOv2-L/14, FWD L3 and the final table: `code/final/` |
| Appendix: class-balanced protocol (200 + 200 at 128 px, 20 redraws; CC-NET FID 65.5 vs CBIS-DDSM, 93.1 vs BCDR) | `results/CLASS_BALANCED_DISTANCES.csv` | `code/class_balanced_distances.py`, `code/class_balanced_outputs.py` |

`EXTENDED_METRIC_RESULTS.csv` and `CLEAN_MCGAN_FID_FRD.csv` are the intermediate tables that `TABLE_IMAGE_DISTANCES.csv`
combines. Use the clean MC-GAN row; an older "MC-GAN" row in earlier studies refers to the mammo_dp released pool.

## 03 · Augmentation across privacy budgets (paper §3.2 and the appendix full-results table)

| Paper item | Result | Code |
|---|---|---|
| Real vs Mixed vs Pretrain at ε = 0.1 (both backbones, 10 seeds) | `results/R2_SUMMARY.csv`, `results/R2_CONTRASTS.csv` | `classification/eps01_study.py`, `synpre_ext.py`, `r2_analyze.py` |
| DINOv3 Real at the validation-selected rate 10⁻² | `results/R2_ITEM14_DINO_REAL_EPS01_PER_SEED.csv` | `classification/item13_14.py` |
| Routes at ε = 1, 6, 60 (means, per-seed values, paired contrasts) | `results/routes_eps1_6_60/` | launchers `code/swin_launch_*.py`, `code/shell/*.sh`; table `code/route_table.py`, `code/route_table_finalize.py` |
| ε = 1 seeds 45–51 | `results/R2_SUMMARY.csv` | `code/swin_launch_eps1_followup.py` (Swin-T), `classification/r2_driver.py` (DINOv3) |
| Learning-rate selection at ε = 1 (validation AUPRC, benign positive; grid 10⁻⁵…10⁻²) | `results/lr_selection/` | `code/analyze_eps1_followup.py`, `code/analyze_core_swin.py`, `code/analyze_lr_extension*.py`, `code/T1_lr_analysis.py` |
| Gain at ε = 0.1 minus gain at ε = 1 | `results/R3_ITEM05_DID_EPS01_MINUS_EPS1.csv` | `classification/r3_analyze.py` |
| Achieved ε of the full run and the selected checkpoint | `results/ITEM05_ACHIEVED_EPSILON_*.csv` | `classification/item05_achieved_eps.py` |
| Figure: AUROC vs ε | `../figures/FIG_ITEM16_AUROC_VS_EPS.pdf`, `ITEM16_NUMBERS.csv` | `classification/fig16_v2.py` |
| Figure: learning-rate sensitivity | `../figures/FIG_LR_GAIN_v2.pdf`, `LR_GAIN_v2_NUMBERS.csv` | `classification/fig_lr_gain_v2.py` |

No single script writes the appendix full-results table. Its values are in `R2_SUMMARY.csv` (ε = 0.1 and ε = 1 ten-seed
rows) and `routes_eps1_6_60/CONDITION_METRICS.csv`; `code/eps01_table_block.py` writes the ε = 0.1 block.

## 04 · Synthetic pretraining (paper §3.3)

| Paper item | Result | Code |
|---|---|---|
| Pretrain route at ε = 1, 6, 60 and the synthetic-only / non-private reference rows | `03_privacy_budgets/results/routes_eps1_6_60/` | `code/prepare_study.py`, `code/run_study.py`, `code/run_swin_synpre_only.py`, `code/export_results.py` |
| Pretrain at ε = 0.1 and ε = 1 (10 seeds) | `03_privacy_budgets/results/R2_SUMMARY.csv` | `classification/synpre_ext.py`, `classification/q345_driver.py` |
| Fine-tuning gain over the exact synthetic starting head | `results/R3_ITEM12_FT_GAIN_OVER_START_HEAD.csv`, `../figures/FIG_FT_GAIN_OVER_START_HEAD.pdf` | `classification/r3_analyze.py`, `fig_ft_gain.py` |
| Starting head is identical across fine-tuning runs | `results/R2_ITEM09_INIT_IDENTITY.csv` | `classification/r2_analyze.py` |

## 05 · Alternative sources of training patches (paper §3.4)

| Paper item | Result | Code |
|---|---|---|
| Five synthetic pools, same Swin-T head at ε = 1, 73.1 % share, seeds 42–44 (CC-NET − clean MC-GAN: 0.081 / 0.086) | `results/GENERATOR_DOWNSTREAM_*.csv` | `code/generator_downstream/` (trainer: `classification/trainer_variants/train_classifier_generator_downstream.py`) |
| Real + VinDr augmentation at ε = 0.1 and 1 | `03_privacy_budgets/results/R2_SUMMARY.csv`, `R2_CONTRASTS.csv` | `classification/r2_driver.py` |
| VinDr vs CC-NET as pretraining source | `results/R3_ITEM07_VINDR_PRETRAIN_ABSOLUTE.csv` | `classification/q345_driver.py`, `r3_analyze.py` |
| Discussion: exploratory synthetic-only screen (CC-NET 0.734 / 0.693, MC-GAN 0.565 / 0.591) | not released (the summary file also holds EUCanImage results) | `code/exploratory_screen/` |

The exploratory screen trained the full Swin-T without DP on seeds 42, 123 and 456, and used the **mammo_dp released**
MC-GAN pool, not the clean retrained one. Its protocol used the test sets for model selection, which is why the paper
treats it as exploratory.

## 06 · Controls and statistics (paper §2.5, §3.5)

| Paper item | Result | Code |
|---|---|---|
| Table 2: ε = 0.1 controls (matched schedule, shuffled labels, Real + VinDr) | `03_privacy_budgets/results/R2_SUMMARY.csv`, `R2_CONTRASTS.csv` | `classification/r2_driver.py`, `make_permuted_pool.py`, `r2_analyze.py` |
| Gradient-to-noise ratios at ε = 0.1 | `results/R2_ITEM13_GRADIENT_TO_NOISE.csv` | `classification/item13_14.py` |
| DINOv3 gradient-to-noise ratios at ε = 0.1 (Real, Mixed, Shuffled labels; seeds 42–51; seed 42 reproduces the paper run bit for bit) | `results/gradient_to_noise_dinov3_eps01/` | `code/dinov3_gradient_to_noise_eps01/` (paper trainer `train_dino.py` plus the logging-only diff `DINO_DIAG_LOGGING_ONLY.diff`) |
| Schedule matching and shuffled labels at ε = 1 and 6; checkpoint selection by validation AUROC | `results/eps1_6_controls/CONTRASTS.csv` | `code/eps1_6_controls/` (trainer: `classification/trainer_variants/train_classifier_instrumented.py`) |
| Gradient-to-noise ratios at ε = 1 and 6 | `results/gradient_to_noise_eps1_6/` | `code/eps1_6_controls/` |
| Shuffled labels at ε = 6, reference rate 10⁻⁵ (seeds 42–44) | `results/eps6_reference_lr_controls/` | `code/eps6_reference_lr_controls/analyze_results.py` |
| BCDR grouping: 127 metadata-matched groups and image-level resampling | `results/R3_ITEM08_BCDR127_COUNTS.csv`, `results/R3_CONTRASTS.csv` | `classification/r3_analyze.py` |
| Multiplicity: three families, 28 contrasts, Holm and Bonferroni | `results/R3_ITEM06_MULTIPLICITY_28.csv`, `results/R2_ITEM11_*` | `classification/item11_multiplicity.py` |

## 07 · Synthetic share and δ (paper §3.5, appendix)

| Paper item | Result | Code |
|---|---|---|
| Nested pools of 0, 276, 552, 1,104, 2,208, 3,000 synthetic patches at ε = 6 (Swin-T, 10⁻⁵ and 10⁻³, matched controls, 5,000 draws) | `results/share/` | pools `code/share/build_nested_pools.py`, `build_276_pool.py`; runs `run_lr1e-5*.sh`, `run_lr1e-3*.py`; analysis `analyze.py`, `present.py`, `validate.py` |
| Figure: AUROC by synthetic share | `../figures/FIG_ITEM18_SHARE_AUROC.pdf`, `ITEM18_SHARE_NUMBERS.csv` | `classification/item18_share_figure.py` |
| δ from 10⁻⁷ to 10⁻⁴ (and 10⁻², 10⁻¹ diagnostics) at ε = 6 | `results/delta/DELTA_FULL_COMPARISON.csv` (appendix table), `DELTA_SUMMARY.csv`, `DELTA_PAIRED_CONTRASTS.csv`, `DELTA_NOISE_CALIBRATION.csv` | `code/delta/` |

## 08 · Nearest-neighbour check (paper §3.5)

| Paper item | Result | Code |
|---|---|---|
| CC-NET vs training patches: DINOv3 cosine and 1 − SSIM, thresholds from test-to-train distances, pre-stated removal rule | `results/ITEM15_NN_TABLE.csv`, `results/ITEM15_REMOVAL_RULES.json` | `classification/q4_memorisation.py`, `q4_ssim_followup.py`, `item15_nn_table.py` |

## 09 · Membership inference (paper §2.5, §3.6, appendix A.5)

| Paper item | Result | Code |
|---|---|---|
| Offline LiRA: 16 shadows per configuration on half of the 1,296-patch pool, margin score; members = training, non-members = validation | `results/lira/LIRA_SUMMARY.csv`, `LIRA_PER_RUN.csv`, `LIRA_SHADOW_CHECK_PER_SHADOW.csv`, `LIRA_INFO.json` | `code/lira_features.py`, `lira_shadow.py`, `lira_score.py`, `test_features.py`, `extra_targets.py`; launcher `code/lira/run_shadows.sh` |
| Loss attack (Yeom et al.) | `results/loss_attack/` | `code/mia_loss_attack.py` |
| Positive control (attack on a deliberately overfitted head) and the synthetic-route attack | `results/positive_control/` | `code/positive_control.py`, `code/syn_attack.py` |
| Membership risk over training (epochs 5–300, all budgets) and the early non-private study (epochs 1–5) | `results/ckpt_study/`, `results/ckpt_early/` | `code/ckpt_run.py`, `ckpt_score.py`, `ckpt_groups.py`, `early_match.py`; launchers `code/ckpt_study/`, `code/ckpt_early/` |
| Hard patches (lowest out-of-training margin) | `results/ckpt_study/CKPT_GROUPS_SUMMARY.csv` | `code/ckpt_groups.py` |
| Clinical subgroups from CBIS-DDSM metadata (density, subtlety, margins, shape, BI-RADS, pathology; bootstrap, Holm over 17 groups) | `results/meta/META_GROUPS_SUMMARY.csv`, `META_GROUPS_KEY.csv` | `code/meta_map.py`, `code/meta_groups.py` |
| ε = 6 minus ε = 1 AUROC gain (paired patient bootstrap) | printed by the script | `code/eps_gain.py` |
| Figure: membership risk against accuracy over training | `../figures/FIG_MIA_VS_AUROC.pdf` | `code/fig_mia_vs_auroc.py` |

The patch-to-metadata table built by `meta_map.py` is not released, because it lists image names and patient IDs.
`meta_groups.py` needs it; rebuild it from the CBIS-DDSM `mass_case_description_train_set.csv`.

## Figures

| Figure | File | Code |
|---|---|---|
| CC-NET generation and Mixed training (pipeline) | `../figures/FIG_PIPELINE_v2.pdf` | `classification/fig_pipeline_v2.py` |
| Real vs CC-NET examples | not released (shows patient images) | `../figures/code/real_vs_ccnet_figure.py` |
| Patch example, framework diagram | not released | drawn by hand |
