# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 121d9d3ce7f2aec17bff9279d65c21f39fce2e296e3ea65ddf93f089fe9bd4f9
"""Independent numeric, source-integrity and PDF checks for the finished package."""
import importlib.util
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_auc_score, average_precision_score

O = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("analysis_module", O / "analyze.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
P = pd.read_csv(O / "LAMBDA_SEED_RESULTS.csv")
S = pd.read_csv(O / "LAMBDA_CONDITION_SUMMARY.csv")
C = pd.read_csv(O / "LAMBDA_PAIRED_CONTRASTS_BOTH_LR.csv")
F = pd.read_csv(O / "FIGURE_DATA.csv")
Z = np.load(O / "BOOTSTRAP_METRICS.npz")
assert len(P) == 132 and len(S) == 88 and len(C) == 80
assert P.groupby(["lr", "condition", "dataset"]).seed.apply(lambda x: set(x) == {42, 43, 44}).all()
assert len(P.drop_duplicates(["lr", "condition", "seed"])) == 66
for _, r in C.iterrows():
    a, b = f"share{r.nominal_share}", r.comparator
    seed_diff = []
    for seed in (42, 43, 44):
        f = P[(P.lr == r.lr) & (P.seed == seed) & (P.dataset == r.dataset)]
        seed_diff.append(float(f[f.condition == a][r.metric.lower()].iloc[0] - f[f.condition == b][r.metric.lower()].iloc[0]))
    ds = "bcdr" if r.dataset == "BCDR" else "cbis_ddsm"
    metric = 0 if r.metric == "AUROC" else 1
    draws = (Z[f"lr{r.lr:g}_{a}_{ds}"] - Z[f"lr{r.lr:g}_{b}_{ds}"]).mean(axis=0)[:, metric]
    lo, hi = np.quantile(draws, [.025, .975])
    assert np.allclose([np.mean(seed_diff), np.std(seed_diff, ddof=1), lo, hi],
                       [r.mean_delta, r.seed_sd, r.bootstrap_ci_lower, r.bootstrap_ci_upper], atol=1e-14, rtol=0)
    halfwidth = t.ppf(.975, 2) * np.std(seed_diff, ddof=1) / np.sqrt(3)
    assert np.allclose([np.mean(seed_diff)-halfwidth, np.mean(seed_diff)+halfwidth],
                       [r.seed_t95_lower, r.seed_t95_upper], atol=1e-14, rtol=0)
    assert len(draws) == r.valid_bootstrap_draws == 5000
# Ties and omitted groups: exercise both fractional and integer weights against sklearn.
y = np.array([0, 1, 0, 1, 1, 0])
p = np.array([.8, .8, .2, .4, .4, .2])
W = np.array([[1., 2., 0., 3., 1., 0.], [.5, 1., 2., 0., .5, 3.]])
ours = mod.weighted_metrics(p, y, W)
expected = np.array([[roc_auc_score(y, p, sample_weight=w), average_precision_score(y, p, sample_weight=w)] for w in W])
assert np.allclose(ours, expected, atol=1e-14, rtol=0)
# All rounded LaTeX numeric cells must equal the independently loaded CSV rows.
table_cells = 0
for name, lrs in [("LAMBDA_TUNED_TABLE.tex", [.001]), ("LAMBDA_LR_COMPARISON.tex", [.00001, .001])]:
    text = (O / name).read_text()
    values = re.findall(r"\$(\d+\.\d{3}) \\pm (\d+\.\d{3})\$", text)
    expected = []
    for lr in lrs:
        for c in dict.fromkeys(P[P.lr == lr].condition):
            for ds in ("CBIS-DDSM", "BCDR"):
                for m in ("AUROC", "AUPRC"):
                    r = S[(S.lr == lr) & (S.condition == c) & (S.dataset == ds) & (S.metric == m)].iloc[0]
                    expected.append((f"{r['mean']:.3f}", f"{r.seed_sd:.3f}"))
    assert values == expected
    table_cells += len(values)
for _, r in F.iterrows():
    if r.figure == "PAIRED":
        share, comparator = r.condition.split("-", 1)
        c = C[(C.lr == .001) & (C.dataset == r.dataset) & (C.metric == r.metric) &
              (C.nominal_share == int(share[5:])) & (C.comparator == comparator)].iloc[0]
        assert np.allclose([r["mean"], r.bootstrap_ci_lower, r.bootstrap_ci_upper],
                           [c.mean_delta, c.bootstrap_ci_lower, c.bootstrap_ci_upper], atol=1e-14, rtol=0)
    else:
        lrtext, metric = r.figure[2:].split("_", 1)
        c = S[(S.lr == float(lrtext)) & (S.dataset == r.dataset) & (S.metric == metric) & (S.condition == r.condition)].iloc[0]
        assert np.allclose([r["mean"], r.seed_sd], [c["mean"], c.seed_sd], atol=1e-14, rtol=0)
sources = pd.read_csv(O / "SOURCE_ARTIFACTS.csv")
for _, r in sources.iterrows():
    assert mod.sha(r.path) == r.sha256, r.path
pdfs = list((O / "figures").glob("*.pdf"))
assert len(pdfs) == 5
for pth in pdfs + [O / "PREVIEW.pdf"]:
    info = subprocess.run(["pdfinfo", str(pth)], check=True, capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info)[1])
    assert pages == (8 if pth.name == "PREVIEW.pdf" else 1)
log = (O / "PREVIEW.log").read_text()
assert not re.search(r"Overfull|Undefined control sequence|LaTeX Error|undefined references", log)
result = dict(completed=datetime.now().astimezone().isoformat(), passed=True, original_sources_unchanged=len(sources),
              checked_paired_contrasts=len(C), checked_latex_metric_cells=table_cells, figure_data_rows=len(F),
              vector_pdf_figures=5, preview_pages=8, preview_compiles_without_overfull_or_latex_errors=True,
              malignant_positive=True, seeds_per_condition=3, valid_bootstrap_draws_per_dataset=5000,
              overleaf_updated=False, missing_resources=["writing_style.md", "active Overleaf manuscript session"],
              limitations=["BCDR reconstructed filename groups", "exploratory unadjusted comparisons", "three training seeds",
                           "test bootstrap conditional on trained seeds", "cross-study LR comparison is descriptive",
                           "classifier record-level DP only; validation selection and generator excluded"])
(O / "FINAL_VALIDATION.json").write_text(json.dumps(result, indent=2)+"\n")
complete = json.loads((O / "ANALYSIS_COMPLETE.json").read_text())
complete.update(presentation_validation_pending=False, final_validation="FINAL_VALIDATION.json", standalone_preview_compiled=True)
(O / "ANALYSIS_COMPLETE.json").write_text(json.dumps(complete, indent=2)+"\n")
print(json.dumps(result, indent=2))
