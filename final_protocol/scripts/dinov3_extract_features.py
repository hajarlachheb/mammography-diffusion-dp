#!/usr/bin/env python3
"""Extract frozen DINOv3 features for the clean Richard protocol splits (MIDL DINOv3 study, v1).

Design (pre-specified before any DINOv3 result exists):
  * Backbone: official Meta DINOv3 ViT-S/16 LVD-1689M (Meta release file dinov3_vits16_pretrain_lvd1689m-08c60483.pth,
    SHA-256 checked) built with the official facebookresearch/dinov3 code at a pinned commit; eval(), requires_grad=False.
    eval() makes the forward deterministic: DINOv3's RoPE coordinate augmentation and drop-path act only in training.
  * Feature: model(x) = x_norm_clstoken = CLS token after the final LayerNorm (384-d).
  * Preprocessing: identical to the accepted Swin-T recipe -- ImageFolder RGB loader, Resize((224, 224)) "squash",
    ToTensor, Normalize(mean=0.5, std=0.5). This is NOT DINOv3's native ImageNet normalisation; it is kept on purpose
    so that the two backbones see the same tensors (documented deviation).
  * Training augmentation of the recipe = independent RandomHorizontalFlip(0.5) + RandomVerticalFlip(0.5) after the
    resize. Because the frozen backbone is deterministic, we store the 4 flip variants of every training image
    (index v = 2*vflip + hflip) and the head trainer draws v uniformly per sample draw, which is distributionally
    identical to flipping the image and re-running the backbone.
  * Val / test images: one un-flipped variant (as in the recipe's val_transform).

--smoke_random_init builds a randomly initialised ViT-S/16-shaped DINOv3 (no pretrained weights). Its outputs are
pipeline tests only and are tagged SMOKE in the file; they are never results.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import torch
from PIL import Image
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF

OFFICIAL = {
    "source": "Meta official release (dinov3.llamameta.net, DINOv3 License accepted by the author via Meta's request form)",
    "code_repo": "https://github.com/facebookresearch/dinov3",
    "code_commit": "6876159a11b4df116f30f667f8c9888617df0751",
    "code_dir": str(MDP.DINOV3_HOME) + "/dinov3_repo",
    "weights_file": str(MDP.DINOV3_HOME) + "/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "weights_sha256": "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d",
    "weights_bytes": 86531063,
    "builder": "dinov3.hub.backbones.dinov3_vits16",
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_backbone(args):
    import subprocess
    code = OFFICIAL["code_dir"]
    commit = subprocess.check_output(["git", "-C", code, "rev-parse", "HEAD"], text=True).strip()
    if commit != OFFICIAL["code_commit"]:
        sys.exit(f"ABORT: official DINOv3 code at {commit}, expected {OFFICIAL['code_commit']}")
    sys.path.insert(0, code)
    from dinov3.hub.backbones import dinov3_vits16
    meta = {"torch_version": torch.__version__, **{k: v for k, v in OFFICIAL.items()}}
    if args.smoke_random_init:
        torch.manual_seed(0)
        model = dinov3_vits16(pretrained=False)
        meta |= {"SMOKE": True, "weights": "RANDOM INIT -- pipeline test only, not a result"}
    else:
        w = OFFICIAL["weights_file"]
        digest = sha256(w)
        if digest != OFFICIAL["weights_sha256"] or os.path.getsize(w) != OFFICIAL["weights_bytes"]:
            sys.exit(f"ABORT: DINOv3 weights checksum mismatch: {digest}")
        model = dinov3_vits16(pretrained=True, weights=w)
        meta |= {"SMOKE": False}
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta |= {"architecture": type(model).__name__ + " ViT-S/16, 12 blocks, 6 heads, 4 storage tokens, RoPE",
             "hidden_size": model.embed_dim, "n_backbone_params": sum(p.numel() for p in model.parameters()),
             "n_trainable_backbone_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
             "mode": "eval", "pooling": "model(x) = x_norm_clstoken (CLS token after final LayerNorm)"}
    return model, meta


RESIZE = transforms.Resize((224, 224))
TAIL = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])


def variants(img, n_variants):
    img = RESIZE(img)
    if n_variants == 1:
        return [TAIL(img)]
    out = []
    for v in range(4):  # v = 2*vflip + hflip, same order as the trainer
        x = img
        if v & 1:
            x = TF.hflip(x)
        if v & 2:
            x = TF.vflip(x)
        out.append(TAIL(x))
    return out


@torch.no_grad()
def extract(model, root, n_variants, device, batch, limit_per_class=None):
    ds = datasets.ImageFolder(root)  # default loader converts to RGB, same as the recipe
    samples = ds.samples
    if limit_per_class:
        keep, seen = [], {}
        for s in samples:
            if seen.get(s[1], 0) < limit_per_class:
                keep.append(s); seen[s[1]] = seen.get(s[1], 0) + 1
        samples = keep
    feats, buf = [], []
    def flush():
        x = torch.stack(buf).to(device)
        feats.append(model(x).float().cpu())
        buf.clear()
    for path, _ in samples:
        with open(path, "rb") as f:
            img = Image.open(f).convert("RGB")
        buf.extend(variants(img, n_variants))
        if len(buf) >= batch:
            flush()
    if buf:
        flush()
    F = torch.cat(feats)
    D = F.shape[-1]
    F = F.view(len(samples), n_variants, D) if n_variants > 1 else F.view(len(samples), D)
    return {"features": F, "targets": torch.tensor([t for _, t in samples]),
            "relative_paths": [os.path.relpath(p, root) for p, _ in samples],
            "link_targets": [os.path.realpath(p) for p, _ in samples],
            "class_to_idx": ds.class_to_idx, "root": root, "n_variants": n_variants}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_root", default=str(MDP.DATA) + "/clean_richard_stage1_v1/realsyn_train")
    ap.add_argument("--val_root", default=str(MDP.DATA) + "/cbis-ddsm/val")
    ap.add_argument("--cbis_test_root", default=str(MDP.DATA) + "/cbis-ddsm/test")
    ap.add_argument("--bcdr_test_root", default=str(MDP.DATA) + "/bcdr/test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--smoke_random_init", action="store_true")
    ap.add_argument("--limit_per_class", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    if args.limit_per_class and not args.smoke_random_init:
        sys.exit("ABORT: --limit_per_class is only allowed together with --smoke_random_init")
    out = Path(args.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; never overwritten")
    torch.set_num_threads(args.threads)
    model, meta = load_backbone(args)
    model.to(args.device)
    blob = {"meta": meta, "sets": {}}
    for name, root, nv in [("train_realsyn", args.train_root, 4), ("val", args.val_root, 1),
                           ("cbis_test", args.cbis_test_root, 1), ("bcdr_test", args.bcdr_test_root, 1)]:
        t0 = time.time()
        blob["sets"][name] = extract(model, root, nv, args.device, args.batch, args.limit_per_class)
        n = len(blob["sets"][name]["targets"])
        print(f"{name}: {n} images x {nv} variants in {time.time() - t0:.1f}s", flush=True)
    meta["preprocessing"] = "ImageFolder RGB -> Resize((224,224)) -> [train: 4 H/V flip variants] -> ToTensor -> Normalize(0.5,0.5)"
    tmp = out.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, out)
    print(json.dumps(meta, indent=1))
    print("sha256", sha256(out))


if __name__ == "__main__":
    main()
