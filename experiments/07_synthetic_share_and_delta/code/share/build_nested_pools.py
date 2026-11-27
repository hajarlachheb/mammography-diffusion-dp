#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 21907b45e2b0c8ac57654448e4d4e96a36899a5cfa02db4b3afd684833f58eeb
"""Build the nested, class-balanced synthetic subsets of the lambda (synthetic-fraction) ablation.

lambda = N_syn / (1104 + N_syn). Pre-specified grid (fixed before any lambda result exists):
  0 (0 syn, accepted Stage 1 Real-only), 0.3333 (552), 0.5 (1,104), 0.6667 (2,208), 0.7310 (3,000, accepted Stage 1 Real+CC-NET).
Selection: per class, one fixed random permutation of the 1,500 CC-NET files (numpy default_rng(SELECTION_SEED), file
names sorted first), and subset k takes the first k/2 files of each class's permutation -> balanced and nested
(552 subset of 1,104 subset of 2,208 subset of 3,000). No image is chosen by performance or appearance.
Folders contain symlinks only (no image is copied); real images are the identical 1,104 links of the Stage 1 folders.
The private manifest (filenames + SHA-256 of the link targets) is written outside the public package.
"""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np

SELECTION_SEED = 20261108
SRC = Path("$MDP_DATA/clean_richard_stage1_v1/realsyn_train")
DST = Path("$MDP_DATA/midl_lambda_proportion_v1")
PKG = Path("$MDP_WORKSPACE/analysis/midl_lambda_proportion_ablation_v1")
GRID = {"lam0p3333": 552, "lam0p5000": 1104, "lam0p6667": 2208}
CLASSES = ("is_benign_false", "is_benign_true")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if DST.exists():
    sys.exit(f"ABORT: {DST} exists; never overwritten")
rng = np.random.default_rng(SELECTION_SEED)
order = {}
for c in CLASSES:  # fixed class order -> reproducible draws
    syn = sorted(p.name for p in (SRC / c).iterdir() if not p.name.startswith("real__"))
    assert len(syn) == 1500, (c, len(syn))
    order[c] = [syn[i] for i in rng.permutation(len(syn))]
reals = {c: sorted(p.name for p in (SRC / c).iterdir() if p.name.startswith("real__")) for c in CLASSES}
assert sum(map(len, reals.values())) == 1104
rows = []
for name, k in GRID.items():
    for c in CLASSES:
        d = DST / f"{name}_train" / c
        d.mkdir(parents=True)
        chosen = order[c][: k // 2]
        for f in reals[c] + chosen:
            target = os.path.realpath(SRC / c / f)
            os.symlink(target, d / f)
            rows.append({"condition": name, "n_syn_total": k, "class": c, "source": "real" if f.startswith("real__") else "ccnet",
                         "file": f, "rank_in_class_permutation": "" if f.startswith("real__") else order[c].index(f),
                         "target": target, "sha256": sha(target)})
# nesting / balance checks
sets = {n: {r["file"] for r in rows if r["condition"] == n and r["source"] == "ccnet"} for n in GRID}
assert sets["lam0p3333"] < sets["lam0p5000"] < sets["lam0p6667"]
for n, k in GRID.items():
    for c in CLASSES:
        assert sum(r["condition"] == n and r["class"] == c and r["source"] == "ccnet" for r in rows) == k // 2
PRIV = PKG / "manifests_private_excluded"
with open(PRIV / "LAMBDA_SUBSET_MANIFEST_PRIVATE.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary = {"selection_seed": SELECTION_SEED, "rng": "numpy.random.default_rng(seed).permutation, classes in order " + str(CLASSES),
           "grid": {n: {"n_real": 1104, "n_syn": k, "lambda": round(k / (1104 + k), 4), "syn_per_class": k // 2} for n, k in GRID.items()},
           "nested": True, "folders": str(DST), "manifest_sha256": sha(PRIV / "LAMBDA_SUBSET_MANIFEST_PRIVATE.csv")}
json.dump(summary, open(PKG / "configs" / "lambda_subset_selection.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
