# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 8c8c49ef714f9f619d24cb8ac7c186f268972af15af0fedc5c8796137e0b1f27
"""Build the Stage 1 training folders (symlinks only; no image copied or modified).

  <out>/real_train/<class>/real__<name>            1,104 = official CBIS-DDSM train
  <out>/realsyn_train/<class>/{real__,syn__}<name> 4,104 = the same 1,104 + 3,000 CC-NET
  <out>/manifest.csv                               split, source, class, link, target, sha256, patient_id
Validation uses data/cbis-ddsm/val directly (192, never linked into any training folder).
Refuses to run if <out> exists. Asserts: counts, class maps, no val/test/BCDR file or SHA-256 in either
training folder, no synthetic file outside realsyn_train, no CBIS patient shared between train and val/test.
"""
import argparse
import csv
import hashlib
import os
import re
from pathlib import Path

from torchvision import datasets

DATA = Path("$MDP_DATA")
CM = {"is_benign_false": 0, "is_benign_true": 1}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pid(p):
    m = re.search(r"P_\d{5}", Path(p).name)
    return m.group(0) if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=str(DATA / "clean_richard_stage1_v1"))
    out = Path(ap.parse_args().out_root)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing {out}")
    real = datasets.ImageFolder(DATA / "cbis-ddsm/train")
    syn = datasets.ImageFolder(DATA / "synthetic_ldm_ccnet")
    held = {k: datasets.ImageFolder(DATA / v) for k, v in
            {"val": "cbis-ddsm/val", "cbis_test": "cbis-ddsm/test", "bcdr_test": "bcdr/test"}.items()}
    assert real.class_to_idx == syn.class_to_idx == CM and all(h.class_to_idx == CM for h in held.values())
    assert len(real) == 1104 and len(syn) == 3000 and len(held["val"]) == 192
    held_sha = {sha(p) for h in held.values() for p, _ in h.samples}
    held_paths = {os.path.realpath(p) for h in held.values() for p, _ in h.samples}
    held_pat = {pid(p) for k in ("val", "cbis_test") for p, _ in held[k].samples}
    rows = []
    for folder, sources in (("real_train", [("real", real)]), ("realsyn_train", [("real", real), ("syn", syn)])):
        for src, ds in sources:
            for p, c in ds.samples:
                h = sha(p)
                assert h not in held_sha and os.path.realpath(p) not in held_paths
                if src == "real":
                    assert pid(p) and pid(p) not in held_pat
                cls = ds.classes[c]
                dst = out / folder / cls / f"{src}__{Path(p).name}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(p, dst)
                rows.append({"split": folder, "source": src, "class": cls, "link": str(dst), "target": p,
                             "sha256": h, "patient_id": pid(p) if src == "real" else ""})
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for folder, n in (("real_train", 1104), ("realsyn_train", 4104)):
        ds = datasets.ImageFolder(out / folder)
        assert len(ds) == n and ds.class_to_idx == CM, (folder, len(ds))
        print(folder, len(ds), [ds.targets.count(i) for i in (0, 1)])
    print("val (direct)", len(held["val"]), [held["val"].targets.count(i) for i in (0, 1)])


if __name__ == "__main__":
    main()
