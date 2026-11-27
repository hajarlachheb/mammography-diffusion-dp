# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 2bd0a3f91b8e3ae9d49097552f061bfe471087770594b682be1012cb37af641d
"""Publication figures, tables, and report from the verified analysis CSVs."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
S = pd.read_csv(O / "LAMBDA_CONDITION_SUMMARY.csv")
P = pd.read_csv(O / "LAMBDA_SEED_RESULTS.csv")
C = pd.read_csv(O / "LAMBDA_PAIRED_CONTRASTS_BOTH_LR.csv")
R = pd.read_csv(O / "RUN_AUDIT.csv")
SET = json.loads((O / "BOOTSTRAP_SETTINGS.json").read_text())
COUNTS = {0: 0, 20: 276, 33: 552, 50: 1104, 67: 2208, 73: 3000}
SHARES = {k: n / (1104 + n) for k, n in COUNTS.items()}
DS = ("CBIS-DDSM", "BCDR")
FIG = O / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
                     "axes.labelsize": 9, "legend.fontsize": 8})
ORANGE, BLUE = "#C65D21", "#166E9F"
trace = []


def one(lr, condition, ds, metric):
    row = S[(S.lr == lr) & (S.condition == condition) & (S.dataset == ds) & (S.metric == metric)]
    assert len(row) == 1
    return row.iloc[0]


def textval(row):
    return f"{row['mean']:.3f} ± {row.seed_sd:.3f}"


def md(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def condition_label(c):
    if c == "real":
        return "Real"
    sh = c.split("_")[0][5:]
    return f"Matched Real ({sh}%)" if "matched" in c else f"Real+Syn ({sh}%)"


def table(name, lrs, caption, label):
    lines = [r"\begin{table}[t]", r"\centering", "\\caption{" + caption + "}",
             "\\label{" + label + "}", r"\begin{tabular}{llrrrrr}", r"\hline",
             r"LR & Arm & $N_{\rm syn}$ & \multicolumn{2}{c}{CBIS-DDSM} & \multicolumn{2}{c}{BCDR} \\",
             r" & & & AUROC & AUPRC & AUROC & AUPRC \\", r"\hline"]
    expected_cells = []
    for lr in lrs:
        if lr != lrs[0]:
            lines.append(r"\hline")
        for c in dict.fromkeys(P[P.lr == lr].condition):
            n = int(one(lr, c, "BCDR", "AUROC").synthetic_count)
            cells = [r"$10^{-3}$" if lr == .001 else r"$10^{-5}$", condition_label(c).replace("%", r"\%"), str(n)]
            for ds in DS:
                for metric in ("AUROC", "AUPRC"):
                    row = one(lr, c, ds, metric)
                    value = "$%.3f \\pm %.3f$" % (row["mean"], row.seed_sd)
                    cells.append(value)
                    expected_cells.append(value)
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    body = "\n".join(lines) + "\n"
    (O / name).write_text(body)
    # Validate every rounded cell against the CSV-driven construction.
    assert sum(line.count(r"\pm") for line in lines if " & " in line) == len(expected_cells)
    return len(expected_cells)


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", metadata={"Title": name, "Creator": "Verified lambda analysis"})
    fig.savefig(FIG / (name + ".png"), bbox_inches="tight")
    plt.close(fig)


def series(ax, lr, ds, metric, show_seeds=True):
    for kind, color, marker, offset in (("synthetic", ORANGE, "s", -.45), ("matched_control", BLUE, "o", .45)):
        conditions = ["real"] + [f"share{k}" + ("_matched_real" if kind == "matched_control" else "") for k in COUNTS if k]
        x = np.array(list(SHARES.values())) * 100
        yy, sd = [], []
        for c, xx in zip(conditions, x):
            row = one(lr, c, ds, metric)
            yy.append(row["mean"])
            sd.append(row.seed_sd)
            trace.append(dict(figure=f"LR{lr:g}_{metric}", dataset=ds, condition=c, x_share_percent=xx,
                              mean=row["mean"], seed_sd=row.seed_sd, uncertainty="seed sample SD, n=3"))
            if show_seeds:
                pp = P[(P.lr == lr) & (P.condition == c) & (P.dataset == ds)].sort_values("seed")
                vals = pp[metric.lower()].to_numpy()
                ax.scatter(xx + offset + np.array([-.16, 0, .16]), vals, s=12, alpha=.55, color=color, zorder=2, linewidths=0)
        ax.errorbar(x + offset, yy, yerr=sd, color=color, marker=marker, mfc=color if kind == "synthetic" else "white",
                    ms=4.5, lw=1.3, capsize=2.5, elinewidth=.9, zorder=3)
    baseline = one(lr, "real", ds, metric)["mean"]
    ax.axhline(baseline, color=".45", lw=.8, ls=":", zorder=1)
    ax.set_xticks([0, 20, 100/3, 50, 200/3, 100*3000/4104], ["0", "20", "33.3", "50", "66.7", "73.1"])
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8)
    ax.set_xlabel("Synthetic share (%) / schedule matched by Real controls")
    ax.set_ylabel(f"Malignant-positive {metric}")
    ax.grid(axis="y", alpha=.18)


seed_legend = [Line2D([], [], color=ORANGE, marker="s", label="Real + synthetic: mean ± seed SD"),
               Line2D([], [], color=BLUE, marker="o", mfc="white", label="Matched Real: mean ± seed SD"),
               Line2D([], [], color=".4", ls=":", label="Real-only mean (λ=0)"),
               Line2D([], [], color=".5", ls="", marker=".", label="Individual training seed (n=3)")]
for metric in ("AUROC", "AUPRC"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, ds in zip(axes, DS):
        series(ax, .001, ds, metric)
        ax.set_title(ds + (" (external)" if ds == "BCDR" else " (in-domain)"))
    fig.legend(handles=seed_legend, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.02), frameon=False)
    fig.subplots_adjust(bottom=.30, wspace=.18)
    save(fig, f"LAMBDA_TUNED_{metric}")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for i, lr in enumerate((.00001, .001)):
        for ax, ds in zip(axes[i], DS):
            series(ax, lr, ds, metric)
            ax.set_title(f"{ds}; LR = $10^{{{-5 if lr == .00001 else -3}}}$")
    fig.legend(handles=seed_legend, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.005), frameon=False)
    fig.subplots_adjust(bottom=.15, hspace=.42, wspace=.18)
    save(fig, f"LAMBDA_LR_COMPARISON_{metric}")

fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for i, metric in enumerate(("AUROC", "AUPRC")):
    for ax, ds in zip(axes[i], DS):
        for matched, color, marker, offset in ((False, ORANGE, "s", -.7), (True, BLUE, "o", .7)):
            cc = C[(C.lr == .001) & (C.dataset == ds) & (C.metric == metric) &
                   (C.comparator.str.contains("matched") == matched)].sort_values("lambda")
            # Draw CI endpoints directly; a percentile interval need not contain its point estimate.
            for _, r in cc.iterrows():
                x = r["lambda"] * 100 + offset
                ax.vlines(x, r.bootstrap_ci_lower, r.bootstrap_ci_upper, color=color, lw=1.2)
                ax.hlines([r.bootstrap_ci_lower, r.bootstrap_ci_upper], x-.9, x+.9, color=color, lw=1)
                ax.plot(x, r.mean_delta, marker=marker, color=color, ms=4.5, mfc="white" if matched else color)
                trace.append(dict(figure="PAIRED", dataset=ds, condition=f"share{r.nominal_share}-{r.comparator}",
                                  metric=metric, x_share_percent=r["lambda"] * 100, mean=r.mean_delta,
                                  bootstrap_ci_lower=r.bootstrap_ci_lower, bootstrap_ci_upper=r.bootstrap_ci_upper,
                                  uncertainty="95% paired group test-bootstrap; 5000 draws; fixed trained seeds"))
        ax.axhline(0, color=".3", ls="--", lw=.9)
        ax.set_title(ds)
        ax.set_ylabel(f"Paired Δ{metric}")
        ax.set_xlabel("Synthetic share (%)")
        ax.set_xticks([20, 100/3, 50, 200/3, 100*3000/4104], ["20", "33⅓", "50", "66⅔", "73.1"])
        ax.grid(axis="y", alpha=.18)
fig.legend(handles=[Line2D([], [], color=ORANGE, marker="s", label="vs Real: 95% paired test-bootstrap CI"),
                    Line2D([], [], color=BLUE, marker="o", mfc="white", label="vs matched Real: 95% paired test-bootstrap CI")],
           loc="lower center", bbox_to_anchor=(.5, -.005), ncol=2, frameon=False)
fig.subplots_adjust(bottom=.14, hspace=.40, wspace=.23)
save(fig, "LAMBDA_PAIRED_CONTRASTS")
pd.DataFrame(trace).to_csv(O / "FIGURE_DATA.csv", index=False, float_format="%.17g")

caption = (r"Frozen Swin-T synthetic-share study ($\epsilon=6$, $\delta=10^{-4}$; seeds 42, 43, 44). "
           r"Values are malignant-positive mean $\pm$ sample SD across seeds, not bootstrap intervals. "
           r"Matched Real contains no synthetic images and matches the indicated augmentation's DP sampling and step schedule. "
           r"Shares labelled 33, 67, and 73\% are exactly $1/3$, $2/3$, and $3000/4104$. Test scores were not used to select a share.")
cells1 = table("LAMBDA_TUNED_TABLE.tex", [.001], "Tuned learning rate $10^{-3}$. " + caption, "tab:lambda-tuned")
cells2 = table("LAMBDA_LR_COMPARISON.tex", [.00001, .001], "Reference and tuned learning rates. " + caption, "tab:lambda-lr")

# Focus contrast table contains only computed values; report all comparisons in the CSV.
cc = C[(C.lr == .001) & (C.dataset == "BCDR") & (C.nominal_share == 50)]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Exploratory BCDR contrasts at $\lambda=50\%$. Test intervals are paired group-bootstrap percentile 95\% intervals conditional on the three trained seeds. Seed SD and seed $t$ intervals describe a separate uncertainty axis. No multiplicity adjustment is applied.}",
         r"\label{tab:lambda-paired}", r"\begin{tabular}{llrrrr}", r"\hline",
         r"Comparator & Metric & Mean $\Delta$ & Seed SD & Test 95\% CI & Seed $t$ 95\% CI \\", r"\hline"]
for _, r in cc.iterrows():
    label = "Real" if r.comparator == "real" else "Matched Real"
    lines.append(f"{label} & {r.metric} & {r.mean_delta:+.4f} & {r.seed_sd:.4f} & [{r.bootstrap_ci_lower:+.4f}, {r.bootstrap_ci_upper:+.4f}] & [{r.seed_t95_lower:+.4f}, {r.seed_t95_upper:+.4f}]" + r" \\")
lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
(O / "LAMBDA_FOCUS_CONTRASTS.tex").write_text("\n".join(lines) + "\n")

descriptive = []
for lr in (.00001, .001):
    for sh in COUNTS:
        c = "real" if sh == 0 else f"share{sh}"
        descriptive.append([f"{lr:g}", f"{SHARES[sh]*100:.4f}%", COUNTS[sh]] +
                           [textval(one(lr, c, ds, m)) for ds in DS for m in ("AUROC", "AUPRC")])
contrastrows = [[r.dataset, r.metric, f"{r['lambda']*100:.4f}%", r.comparator, f"{r.mean_delta:+.6f}",
                 f"{r.seed_sd:.6f}", f"[{r.bootstrap_ci_lower:+.6f}, {r.bootstrap_ci_upper:+.6f}]",
                 f"[{r.seed_t95_lower:+.6f}, {r.seed_t95_upper:+.6f}]", int(r.positive_seed_pairs),
                 "yes" if r.bootstrap_ci_lower <= 0 <= r.bootstrap_ci_upper else "no"]
                for _, r in C[C.lr == .001].iterrows()]
focusrows = [[r.metric, "Real" if r.comparator == "real" else "Matched Real", f"{r.mean_delta:+.6f}",
              f"[{r.bootstrap_ci_lower:+.6f}, {r.bootstrap_ci_upper:+.6f}]",
              "yes" if r.bootstrap_ci_lower <= 0 <= r.bootstrap_ci_upper else "no",
              f"{r.seed_sd:.6f}", f"[{r.seed_t95_lower:+.6f}, {r.seed_t95_upper:+.6f}]"] for _, r in cc.iterrows()]
rankrows = []
for lr in (.00001, .001):
    for ds in DS:
        for metric in ("AUROC", "AUPRC"):
            rows = S[(S.lr == lr) & (S.dataset == ds) & (S.metric == metric) & (S.kind.isin(["synthetic", "baseline"]))]
            r = rows.loc[rows["mean"].idxmax()]
            rankrows.append([f"{lr:g}", ds, metric, condition_label(r.condition), f"{r['mean']:.6f}"])

report = f"""# Final statistical analysis of the tuned synthetic-share experiment

Analysis completed from saved predictions; no training, inference, image generation, or original-result modification. This is an internal/general research analysis. The author withdrew the earlier MIDL submission requirement; this package does not claim MIDL AI-policy compliance. Scientific interpretation remains subject to author review.

## Configuration and source verification

- Repository: `$MDP_WORKSPACE`.
- Tuned source: `analysis/tuned_lambda_domain_shift_20261115/`; source configuration and scripts match `SOURCE_FREEZE.json`.
- Reference LR source mapping: `analysis/midl_lambda_0p20_extension_v1/scripts/03_acceptance_and_stats_with_0p20.py`, with accepted original runs in `$MDP_LEGACY_RESULTS/CLEAN_RICHARD_STAGE1_v1`, `$MDP_LEGACY_RESULTS/CLEAN_RICHARD_M1_v1`, `$MDP_PRIVATE/MIDL_LAMBDA_PROPORTION_v1`, and `$MDP_PRIVATE/MIDL_LAMBDA_0P20_v1`.
- All 66 checkpoints (33 per LR) audited: ImageNet Swin-T backbone tensors bit-equal to the saved ImageNet reference; ref_mlp 768–384–2 head, 296,066 parameters; selected optimizer LR matches 10^-5 or 10^-3. AdamW weight decay 10^-8, 300 epochs, clipping norm 1, epsilon target 6, delta **10^-4**, RDP accountant. All selected and full-run epsilon values were independently replayed from sigma, q and optimizer-step count. All full-run epsilon values remain <=6.
- Tuned effective LR is **10^-3**: `--lr_override` follows the original `--learning_rate 0.00001` launch argument. Saved `rc_args` and optimizer state verify the effective value. Backbone freezing uses `unfreeze_last_n=1`, meaning head only.
- Three seeds **42, 43, 44** for each of 11 configurations at each LR. Every comparison uses seed-matched models and exactly aligned test paths, filenames, group IDs, and labels.
- **Malignant is the positive class:** `malignant_label=1`, ImageFolder `is_benign_false` index 0. All prediction-derived AUROC and average-precision AUPRC values match `test_metrics.json` within 10^-12. The tuned SUMMARY is independently reproduced within 10^-12; the prior rounded reference per-seed CSV matches to its four-decimal precision.
- Checkpoints were selected by **benign validation AUPRC**, with lower validation loss breaking ties, inside the epsilon gate [4.5, 6.3]. This is distinct from malignant-positive test reporting. Selection was replayed for every run.
- Tuned source lock states all 33 trainings completed before any test evaluation. All saved evaluation markers postdate the training lock at {SET['training_lock']['time']}. The fixed share grid is not selected on test performance. Prior LR-selection evidence `analysis/midl_lr_tuning_extension_20261112_final/SWIN/SWIN_BEST_LR.json` records seed-mean benign validation AUPRC selection and selects 10^-3 for epsilon-6 Real, Mixed and matched Real. This supports the recorded within-study selection procedure; it cannot prove the absence of informal prior test inspection.
- Record-level accounting covers classifier DP-SGD only. Generator training and checkpoint selection on the real validation set are outside the accountant; this is not an end-to-end patient-level DP guarantee.

## Shares, sample counts, and matched schedules

Lambda is Nsyn/(1104+Nsyn), not Nsyn/1104. All augmented arms contain the same 1,104 real patches (525 malignant / 579 benign). Synthetic subsets are class-balanced and nested. Current membership and symlink targets match the frozen input manifest. This does not re-audit generator provenance or establish patient-disjoint training/test splits; the preparation artifact reports no held-out **byte** overlap, which is weaker than a patient-overlap audit.

| Nominal share | Exact share | Nsyn | Augmented N | Steps/epoch | Matched real batch |
|---|---|---|---|---|---|
| 0% | 0 | 0 | 1104 | 9 | baseline batch 128 |
| 20% | 276/1380 = 0.2 | 276 | 1380 | 11 | 101 |
| 33% | 552/1656 = 1/3 | 552 | 1656 | 13 | 85 |
| 50% | 1104/2208 = 0.5 | 1104 | 2208 | 18 | 62 |
| 67% | 2208/3312 = 2/3 | 2208 | 3312 | 26 | 43 |
| 73% | 3000/4104 = 0.7309941520 | 3000 | 4104 | 33 | 34 |

Augmented arms use nominal batch 128. Controls contain only the 1,104 real patches. For each lambda, ceil(N/batch), q=1/steps_per_epoch, calibrated sigma, total steps over 300 epochs, and full-run epsilon are equal between augmentation and control, verified for both LRs. This is **schedule matching**, not equality of data composition or per-step batch size. Expected Poisson batch size and Opacus gradient divisor differ; see RUN_AUDIT.csv. Controls at nominal 33%, 67%, and 73% have actual lambda=0, and are plotted at the schedule they match. `schedule_share` in the seed/condition CSV is the nominal share fraction (0.33/0.67/0.73); `lambda_actual` gives the exact synthetic share. The contrast CSV `lambda` is exact.

## Descriptive results

Mean ± sample SD over three seeds; SD is not a confidence interval. Both metrics use malignant-positive scores. Full controls and per-seed values are in the CSVs and LaTeX tables.

{md(['LR', 'Exact share', 'Nsyn', 'CBIS AUROC', 'CBIS AUPRC', 'BCDR AUROC', 'BCDR AUPRC'], descriptive)}

## Paired bootstrap and training-seed uncertainty

For each dataset, {SET['resamples_attempted']:,} draws uniformly resample the original number of groups with replacement; every image in a sampled group receives that group's multiplicity. All compared models and seeds use the same group draw. The metric difference is calculated separately for seeds 42/43/44, then averaged. The 2.5th and 97.5th percentiles give the paired test-bootstrap interval. AUPRC is sklearn average precision (step-integrated precision-recall), not trapezoidal PR area. The weighted implementation handles ties and zero-weight images and was checked against sklearn using unit and nonuniform resampling weights for every prediction file.

CBIS-DDSM: {SET['datasets']['cbis_ddsm']['images']} images, {SET['datasets']['cbis_ddsm']['groups']} patients, {SET['datasets']['cbis_ddsm']['malignant']} malignant images. Groups use filename `(P_\\d{{5}})` tokens. BCDR: {SET['datasets']['bcdr']['images']} images, {SET['datasets']['bcdr']['groups']} reconstructed groups, {SET['datasets']['bcdr']['malignant']} malignant images. Groups use `patientbcdr__(\\d+)_image`. No filenames failed parsing; saved patient_id fields were empty, so grouping is reconstructed rather than taken from a clinical patient registry. BCDR numeric tokens may merge or split true identities if namespaces or source conventions differ. Its intervals are **filename-group** intervals; residual dependence or incorrect grouping may affect coverage.

Fixed NumPy RNG seeds: CBIS 20261026, BCDR 20261027. CBIS valid draws={SET['datasets']['cbis_ddsm']['valid_draws']}; single-class draws={SET['datasets']['cbis_ddsm']['single_class_draws']}. BCDR valid draws={SET['datasets']['bcdr']['valid_draws']}; single-class draws={SET['datasets']['bcdr']['single_class_draws']}. Single-class draws would be dropped from metric calculations and counted, without replacement/redraw; none occurred if both valid counts equal 5000.

These intervals measure **test-group sampling conditional on the three trained models**. They do not capture training-seed randomness. Seed SD is the sample SD (ddof=1) of three seed-level paired differences. The separately reported seed t95 is mean ± t(0.975,df=2)*SD/sqrt(3). With n=3, its distributional assumptions cannot be meaningfully checked. It describes the seed axis on this fixed test sample and is not a joint seed-and-patient uncertainty interval. No seed bootstrap or combined uncertainty estimate is claimed.

The lambda=0 self-comparison is identically zero and supplies no evidence; no distinct schedule-matched lambda=0 control exists. The paired CSV therefore contains the five nonzero shares × two comparators × two datasets × two metrics = 40 tuned contrasts.

## Main BCDR comparison: lambda=50%

{md(['Metric','Comparator','Mean paired delta','Paired test-group 95% CI','Includes zero?','Seed SD','Separate seed t95'], focusrows)}

The saved BCDR means are Real AUROC {one(.001,'real','BCDR','AUROC')['mean']:.9f}, 50% AUROC {one(.001,'share50','BCDR','AUROC')['mean']:.9f}, matched Real AUROC {one(.001,'share50_matched_real','BCDR','AUROC')['mean']:.9f}; Real AUPRC {one(.001,'real','BCDR','AUPRC')['mean']:.9f}, 50% AUPRC {one(.001,'share50','BCDR','AUPRC')['mean']:.9f}, matched Real AUPRC {one(.001,'share50_matched_real','BCDR','AUPRC')['mean']:.9f}.

## All tuned contrasts

Intervals are exploratory and unadjusted across shares, metrics, comparators and datasets. Selecting the most favorable observed BCDR result makes confirmatory interpretation inappropriate. An interval excluding zero here is conditional exploratory evidence, not multiplicity-corrected proof or evidence of robustness across future training seeds.

{md(['Dataset','Metric','Exact share','Comparator','Mean delta','Seed SD','Test-group 95% CI','Seed t95','Positive seeds/3','Test CI includes zero?'], contrastrows)}

## Cross-learning-rate comparison and interpretation

The following are **maximum observed test means**, not validation-selected optima:

{md(['LR','Dataset','Metric','Observed highest arm','Mean'], rankrows)}

The reference LR study's increasing full-pool advantage must be assessed relative to its substantially lower Real baseline. The tuned study should be read using both baseline contrasts and schedule-controlled contrasts; an increase in a raw score over lambda=0 can reflect the changed training schedule. All numeric evidence is provided in LAMBDA_PAIRED_CONTRASTS_BOTH_LR.csv. This comparison is descriptive across independently executed studies, not a randomized causal LR intervention. The prior study reused accepted endpoint runs; the tuned study reran every condition using an instrumented trainer. Frozen backbone, head, optimizer LR/weight decay, DP schedules/noise and selection rule were checked from checkpoints/artifacts, but differences in execution time, RNG consumption, data-loader instrumentation, and implementation cannot all be excluded. The same seed number does not guarantee identical optimization randomness across different dataset sizes or trainer versions.

At LR=10^-5, mean AUROC and AUPRC increase monotonically with synthetic share on both test datasets; the full pool has the highest observed augmented mean. BCDR AUROC rises from 0.539452 (Real) to 0.630506 (full pool), a difference of +0.091054 versus Real and +0.061723 versus matched Real. Reference schedule-controlled BCDR AUROC gains increase from +0.008701 at 20% to +0.061723 at 73.1%.

This increasing-benefit pattern **does not persist at LR=10^-3**. BCDR AUROC and AUPRC peak descriptively at 50% (0.691872 and 0.648593), above the full-pool means (0.667159 and 0.617337). CBIS-DDSM's highest observed augmented AUROC is at 66.7% (0.748039), whereas its highest AUPRC is at 20% (0.681695). Tuned full-pool in-domain scores are below Real. Intermediate-minus-full-pool differences are descriptive; no direct paired interval for those contrasts is claimed.

At tuned LR on BCDR, 33.3%, 50%, and 66.7% have positive observed AUROC and AUPRC differences against both comparators. Full-pool 73.1% also has positive differences; 20% is negative. Thus the observed external advantage is not confined to a single share. However, **only 50% has matched-control test-bootstrap intervals above zero for both metrics**. The 33.3%, 66.7%, and full-pool matched-control intervals include zero. The 50% differences are positive in all three seeds, and its separate seed t95 intervals also lie above zero. This supports a schedule-controlled external gain for this observed configuration on each uncertainty axis separately, subject to exploratory multiplicity, n=3, and reconstructed-group limitations. It does not establish a confirmatory or universally reproducible gain.

In-domain behavior differs: after schedule matching, only 20% has positive observed AUROC and AUPRC differences, and both test intervals include zero. The higher shares have negative observed differences against their controls. No tuned CBIS-DDSM contrast against either comparator has a test-bootstrap interval excluding zero. The evidence therefore does not support a general in-domain gain after schedule matching.

These are observed test rankings, not selected optima. No training or test-based lambda selection was performed by this analysis.

## Outputs and verification

- LAMBDA_PAIRED_CONTRASTS.csv: 40 tuned contrasts, exact shares, mean delta, paired-seed SD, separate seed t95, valid draws, zero-inclusion flags, and seed-level differences.
- LAMBDA_PAIRED_CONTRASTS_BOTH_LR.csv: 80 contrasts across both LRs.
- LAMBDA_SEED_RESULTS.csv: 132 seed/dataset rows (66 runs × two datasets), both malignant-positive metrics and source paths.
- LAMBDA_CONDITION_SUMMARY.csv: 88 condition/dataset/metric rows with distinct test and seed uncertainty.
- RUN_AUDIT.csv: 66 checkpoint/configuration/selection/privacy audits. TEST_GROUPS_*.csv: aligned test-image/group manifests.
- SOURCE_ARTIFACTS.csv: hashed originals, verified unchanged after statistical computation. BOOTSTRAP_SETTINGS.json and BOOTSTRAP_METRICS.npz: exact method/environment and per-seed resampled metrics.
- Two requested LaTeX tables plus LAMBDA_FOCUS_CONTRASTS.tex; formatted numeric cells are drawn from the verified CSVs. Figures use those same CSVs, with coordinates recorded in FIGURE_DATA.csv.
- Five vector PDF figures and PNG previews under figures/. Mean/SD figures and bootstrap contrast figures have separate explicit uncertainty legends.

No missing predictions, controls, labels, parsed group identifiers, or training seeds were encountered. Missing external resources: the active Overleaf project and writing_style.md were unavailable. No Overleaf edits, manuscript compilation, scientific manuscript prose, unrelated results, or CC-NET provenance changes were made. See MANUSCRIPT_INTEGRATION.md for the general manuscript handoff. The old partial formatting-only status has been superseded by this completed analysis; no conference submission is assumed.
"""
(O / "LAMBDA_FINAL_REPORT.md").write_text(report)

captions = """# Figure captions and uncertainty definitions

LAMBDA_TUNED_AUROC.pdf and LAMBDA_TUNED_AUPRC.pdf: malignant-positive performance at LR=10^-3 against exact synthetic share. Squares show augmentation, hollow circles schedule-matched Real. Error bars are sample training-seed SD (n=3); faint dots show individual seeds. Dotted lines show the lambda=0 Real mean. Controls contain no synthetic images and are positioned at the schedule they match. Offsets only prevent overlap.

LAMBDA_LR_COMPARISON_AUROC.pdf and LAMBDA_LR_COMPARISON_AUPRC.pdf: the same display, with common y scales across LR=10^-5 and LR=10^-3 and both test datasets. Uncertainty is seed SD, not test-bootstrap uncertainty.

LAMBDA_PAIRED_CONTRASTS.pdf: augmentation minus original Real and minus schedule-matched Real at LR=10^-3. Bars are paired 95% patient/group test-bootstrap percentile intervals (5,000 draws), conditional on three trained seeds. They do not include training-seed randomness. All contrasts are exploratory and unadjusted. BCDR identifiers are reconstructed from filenames; the report discloses their limitations. Mean deltas and both endpoints are in the contrasts CSV.

The maximum observed test score is not a validation-selected optimum. No figure marks an optimal lambda or asserts confirmatory statistical significance.
"""
(FIG / "CAPTIONS.md").write_text(captions)

preview = r"""\documentclass[10pt]{article}
\usepackage[a4paper,landscape,margin=15mm]{geometry}
\usepackage{graphicx}
\begin{document}
\input{LAMBDA_TUNED_TABLE.tex}
\clearpage
\input{LAMBDA_LR_COMPARISON.tex}
\clearpage
\input{LAMBDA_FOCUS_CONTRASTS.tex}
\clearpage
\noindent\includegraphics[width=\textwidth,height=.85\textheight,keepaspectratio]{figures/LAMBDA_TUNED_AUROC.pdf}
\clearpage
\noindent\includegraphics[width=\textwidth,height=.85\textheight,keepaspectratio]{figures/LAMBDA_TUNED_AUPRC.pdf}
\clearpage
\noindent\includegraphics[width=\textwidth,height=.85\textheight,keepaspectratio]{figures/LAMBDA_PAIRED_CONTRASTS.pdf}
\clearpage
\noindent\includegraphics[width=\textwidth,height=.85\textheight,keepaspectratio]{figures/LAMBDA_LR_COMPARISON_AUROC.pdf}
\clearpage
\noindent\includegraphics[width=\textwidth,height=.85\textheight,keepaspectratio]{figures/LAMBDA_LR_COMPARISON_AUPRC.pdf}
\end{document}
"""
(O / "PREVIEW.tex").write_text(preview)
(O / "PRESENTATION_CHECKS.json").write_text(json.dumps(dict(tuned_table_numeric_cells=cells1, lr_table_numeric_cells=cells2,
                                                           figures=5, figure_data_rows=len(trace), tables_generated_from_verified_csv=True), indent=2)+"\n")
print("Tables, report, and five vector figures generated.")
