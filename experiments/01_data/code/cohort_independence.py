# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: a0de0fc177ee4bbb6261389cd816ac0c0747dc6bf32cd73b3057cb695032f883
"""Read-only cohort independence checks for Stage 1 (train 1,104 / official val 192 / tests / synthetic 3,000).

1. patient-ID overlap (CBIS P_xxxxx) between train, val, test;
2. SHA-256 overlap between every pair of cohorts (incl. BCDR test and the synthetic pool);
3. near-duplicate pixel content across cohorts: max Pearson correlation (64x64 grey) of each val/test image
   to any train image, flagged at > 0.98.
Writes cohort_independence.json.
"""
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import datasets

DATA = Path("$MDP_DATA")
OUT = Path(__file__).resolve().parents[1]
COHORTS = {"cbis_train": "cbis-ddsm/train", "cbis_val": "cbis-ddsm/val", "cbis_test": "cbis-ddsm/test",
           "bcdr_test": "bcdr/test", "ccnet_synthetic": "synthetic_ldm_ccnet"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def feats(paths):
    a = np.stack([np.asarray(Image.open(p).convert("L").resize((64, 64), Image.BILINEAR), np.float32).ravel() for p in paths])
    a -= a.mean(1, keepdims=True)
    a /= a.std(1, keepdims=True) + 1e-6
    return torch.from_numpy(a / np.sqrt(a.shape[1]))


def main():
    sets = {k: datasets.ImageFolder(DATA / v) for k, v in COHORTS.items()}
    res = {"counts": {k: {"images": len(d), "class_counts": np.bincount(d.targets).tolist(), "class_to_idx": d.class_to_idx}
                      for k, d in sets.items()}}
    pats = {k: {re.search(r"P_\d{5}", Path(p).name).group(0) for p, _ in sets[k].samples}
            for k in ("cbis_train", "cbis_val", "cbis_test")}
    res["cbis_patients"] = {k: len(v) for k, v in pats.items()}
    res["cbis_patient_overlap"] = {f"{a}&{b}": len(pats[a] & pats[b]) for a, b in itertools.combinations(pats, 2)}
    hashes = {k: [sha(p) for p, _ in d.samples] for k, d in sets.items()}
    res["sha256_within_cohort_duplicates"] = {k: len(v) - len(set(v)) for k, v in hashes.items()}
    res["sha256_cross_cohort_overlap"] = {f"{a}&{b}": len(set(hashes[a]) & set(hashes[b]))
                                          for a, b in itertools.combinations(hashes, 2)}
    tr = feats([p for p, _ in sets["cbis_train"].samples])
    nd = {}
    for k in ("cbis_val", "cbis_test", "bcdr_test"):
        x = feats([p for p, _ in sets[k].samples])
        m = (x @ tr.T).max(1).values.numpy()
        nd[k] = {"max_corr_to_any_train_max": float(m.max()), "n_above_0.98": int((m > 0.98).sum()),
                 "n_above_0.95": int((m > 0.95).sum()), "median": float(np.median(m))}
    # internal reference: train images vs other train images (excluding self)
    s = tr @ tr.T
    s.fill_diagonal_(-1)
    m = s.max(1).values.numpy()
    nd["cbis_train_vs_other_train (reference)"] = {"max": float(m.max()), "n_above_0.98": int((m > 0.98).sum()),
                                                    "n_above_0.95": int((m > 0.95).sum()), "median": float(np.median(m))}
    res["near_duplicate_pixel_check"] = nd
    json.dump(res, open(OUT / "cohort_independence.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
