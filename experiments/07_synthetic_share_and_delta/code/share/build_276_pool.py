#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 19a7d160d2e3bf05dd4ad05f123f8f244e4ff0e8b863846ac93ac8a0588207e2
"""lambda = 0.20 extension: 1,104 real + 276 CC-NET (138 per class) = 1,380 records; 276/1380 = 0.2 exactly.
Re-derives the per-class permutation of the original ablation (numpy default_rng(20261108), sorted names, classes in
order is_benign_false, is_benign_true) and takes ranks 0..137 of each class. Verifies against the original private
manifest that (i) the re-derived ranks equal the recorded ranks and (ii) the new subset is a strict subset of the
lambda 0.3333 subset (and hence of 0.5, 0.6667, 0.731). Symlinks only, new folder, nothing existing is modified.
"""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np

SELECTION_SEED, K = 20261108, 276
SRC = Path("$MDP_DATA/clean_richard_stage1_v1/realsyn_train")
DST = Path("$MDP_DATA/midl_lambda_proportion_v1_ext/lam0p2000_train")
OLD = Path("$MDP_WORKSPACE/analysis/midl_lambda_proportion_ablation_v1/manifests_private_excluded/LAMBDA_SUBSET_MANIFEST_PRIVATE.csv")
OLD_SHA = "0e9c9d52441128878b1271d47236ea409309e0ded04b2b1ea78c7e24cae04761"
PKG = Path("$MDP_WORKSPACE/analysis/midl_lambda_0p20_extension_v1")
CLASSES = ("is_benign_false", "is_benign_true")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

assert sha(OLD) == OLD_SHA, "original subset manifest changed"
if DST.exists():
    sys.exit(f"ABORT: {DST} exists; never overwritten")
rng = np.random.default_rng(SELECTION_SEED)
order = {}
for c in CLASSES:
    syn = sorted(p.name for p in (SRC / c).iterdir() if not p.name.startswith("real__"))
    assert len(syn) == 1500
    order[c] = [syn[i] for i in rng.permutation(len(syn))]
old = list(csv.DictReader(open(OLD)))
for r in old:  # recorded ranks reproduce
    if r["source"] == "ccnet":
        assert order[r["class"]].index(r["file"]) == int(r["rank_in_class_permutation"]), r["file"]
old33 = {(r["class"], r["file"]) for r in old if r["condition"] == "lam0p3333" and r["source"] == "ccnet"}
reals = {c: sorted(p.name for p in (SRC / c).iterdir() if p.name.startswith("real__")) for c in CLASSES}
assert sum(map(len, reals.values())) == 1104
rows = []
for c in CLASSES:
    d = DST / c; d.mkdir(parents=True)
    for f in reals[c] + order[c][: K // 2]:
        t = os.path.realpath(SRC / c / f); os.symlink(t, d / f)
        rows.append({"condition": "lam0p2000", "n_syn_total": K, "class": c, "source": "real" if f.startswith("real__") else "ccnet",
                     "file": f, "rank_in_class_permutation": "" if f.startswith("real__") else order[c].index(f), "target": t, "sha256": sha(t)})
new = {(r["class"], r["file"]) for r in rows if r["source"] == "ccnet"}
assert len(new) == K and new < old33, "nesting failed"
assert all(sum(r["class"] == c and r["source"] == "ccnet" for r in rows) == K // 2 for c in CLASSES)
real_old = {(r["class"], r["file"], r["sha256"]) for r in old if r["condition"] == "lam0p3333" and r["source"] == "real"}
assert {(r["class"], r["file"], r["sha256"]) for r in rows if r["source"] == "real"} == real_old, "real set differs"
P = PKG / "manifests_private_excluded/LAMBDA_0P20_SUBSET_MANIFEST_PRIVATE.csv"
with open(P, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = {"selection_seed": SELECTION_SEED, "condition": "lam0p2000", "n_real": 1104, "n_syn": K, "syn_per_class": K // 2,
        "lambda": K / (1104 + K), "class_counts_total": [len(reals[c]) + K // 2 for c in CLASSES],
        "ranks_used_per_class": "0..137", "recorded_ranks_reproduced": True, "strict_subset_of_lam0p3333": True,
        "real_images_identical_to_original_ablation": True, "folder": str(DST), "manifest_sha256": sha(P),
        "original_manifest_sha256": OLD_SHA}
json.dump(summ, open(PKG / "configs/lambda_0p20_subset_selection.json", "w"), indent=1); print(json.dumps(summ, indent=1))
