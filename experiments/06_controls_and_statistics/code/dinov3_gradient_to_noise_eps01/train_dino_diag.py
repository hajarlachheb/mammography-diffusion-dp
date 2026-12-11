#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 65aa5d83223ce489c311c4586a0a419a5524f33b6994fcecdc261ce7a9404a25
"""DP-SGD training of a 2-layer head on frozen DINOv3 features (MIDL DINOv3 study, v1).

Mirrors src/training/train_classifier.py (sha 08152e27...) with --richard_finetuning --head_type ref_mlp wherever
technically compatible:
  * head  Linear(D, D/2) -> LeakyReLU(0.2, inplace=False) -> Linear(D/2, 2), PyTorch default init after
    torch.manual_seed(seed) (Swin-T: 768 -> 384 -> 2; DINOv3 ViT-S/16: 384 -> 192 -> 2).
  * AdamW lr 1e-5, wd 1e-8; CrossEntropyLoss(label_smoothing=0.1), mean reduction; 300 epochs; logical batch 128.
  * Opacus 1.5.4 make_private_with_epsilon(epochs=300, target eps, delta=1e-4, max_grad_norm=1.0), RDP accountant,
    secure_mode=False, Poisson sampling with q = 1/ceil(N/128) (DPDataLoader).
  * augmentation: H/V flips via the 4 pre-extracted flip variants, drawn uniformly per sample draw.
  * selection: max benign-positive val AUPRC on the 192 official val images, tie -> lower val loss, only epochs with
    eps in [0.75, 1.05] x target; val loss = mean of per-batch mean losses with batch 128 (as in the recipe).
  * test: AUROC (malignant +), AUPRC malignant +, AUPRC benign + on CBIS-DDSM test and BCDR test, from the reloaded
    selected checkpoint; per-image predictions saved.
Differences from the Swin-T recipe (documented, not hidden): different backbone and feature dim; backbone run once in
eval() mode (Swin-T recipe runs the frozen backbone inside model.train(), i.e. with stochastic depth active);
no BatchMemoryManager (not needed: the logical batch fits in memory; one optimizer step per Poisson batch either way).
"""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import average_precision_score, roc_auc_score

from opacus import PrivacyEngine

MAL, BEN = 0, 1  # ImageFolder: is_benign_false=0 (malignant), is_benign_true=1 (benign)


class FlipFeatureDataset(Dataset):
    def __init__(self, feats, targets):
        self.f, self.t = feats, targets
    def __len__(self):
        return len(self.t)
    def __getitem__(self, i):
        v = int(torch.randint(4, (1,)))  # global torch RNG, seeded; v = 2*vflip + hflip
        return self.f[i, v], self.t[i]


def make_head(d):
    return nn.Sequential(nn.Linear(d, d // 2), nn.LeakyReLU(0.2), nn.Linear(d // 2, 2))


def sha256(path):
    h = hashlib.sha256(); h.update(Path(path).read_bytes()); return h.hexdigest()


@torch.no_grad()
def predict(head, feats, batch=128):
    head.eval()
    return torch.cat([torch.softmax(head(feats[i:i + batch]), 1) for i in range(0, len(feats), batch)])


@torch.no_grad()
def validate(head, feats, targets, criterion, batch=128):
    head.eval()
    losses, probs = [], []
    for i in range(0, len(feats), batch):
        out = head(feats[i:i + batch])
        losses.append(criterion(out, targets[i:i + batch]).item())
        probs.append(torch.softmax(out, 1)[:, BEN])
    p = torch.cat(probs).numpy()
    return float(np.mean(losses)), float(average_precision_score((targets.numpy() == BEN).astype(int), p))


_DIAG = []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--arm", choices=["real", "realsyn", "cperm", "synonly"], required=True)
    ap.add_argument("--no_dp", action="store_true", help="[paper_final] non-private: shuffled DataLoader, no eps gate (as the Swin-T *_INF / SYNONLY_NP runs)")
    ap.add_argument("--init_head", default=None, help="[paper_final] initialise head from this best_head.pth (as Swin-T SYNPRE_DPFT, strategy keep)")
    ap.add_argument("--perm_manifest", default="$MDP_WORKSPACE/analysis/midl_reviewer_controls_evidence_v2/manifests/synthetic_label_permutation.csv")
    ap.add_argument("--epsilon", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-8)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--expect_n", type=int, default=None, help="abort unless the training set has exactly this N")
    ap.add_argument("--allow_smoke", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if (out / "best_head.pth").exists() or (out / "test_metrics.json").exists():
        sys.exit(f"ABORT: {out} already holds a finished run; never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    blob = torch.load(args.features, map_location="cpu", weights_only=False)
    meta = blob["meta"]
    if meta.get("SMOKE") and not args.allow_smoke:
        sys.exit("ABORT: feature file is a SMOKE (random-init) file")
    tr = blob["sets"]["train_realsyn"]
    for s in ("train_realsyn", "val"):
        assert blob["sets"][s]["class_to_idx"] == {"is_benign_false": 0, "is_benign_true": 1}, s
    is_real = torch.tensor([os.path.basename(p).startswith("real__") for p in tr["relative_paths"]])
    if args.arm == "real":
        idx = torch.nonzero(is_real).flatten()
    elif args.arm == "synonly":
        idx = torch.nonzero(~is_real).flatten()
    else:
        idx = torch.arange(len(tr["targets"]))
    Xtr, ytr = tr["features"][idx].contiguous(), tr["targets"][idx].clone().contiguous()
    if args.arm == "cperm":  # same synthetic-label permutation as the Swin-T CPERM arm (reviewer controls manifest)
        import csv as _csv
        perm = {r["synthetic_file"]: r["permuted_class"] for r in _csv.DictReader(open(args.perm_manifest))}
        c2i = blob["sets"]["train_realsyn"]["class_to_idx"]; n_changed = 0
        for j, i in enumerate(idx.tolist()):
            b = os.path.basename(tr["relative_paths"][i])
            if b.startswith("syn__"):
                new = c2i[perm[b[len("syn__"):]]]; n_changed += int(new != int(ytr[j])); ytr[j] = new
        assert len(perm) == 3000
        print(f"cperm: {n_changed} synthetic labels changed by the permutation", flush=True)
    N = len(ytr)
    if args.expect_n is not None and N != args.expect_n:
        sys.exit(f"ABORT: N={N} != expected {args.expect_n}")
    counts = {"n_real": int(is_real[idx].sum()), "n_syn": int((~is_real[idx]).sum()),
              "class_counts": torch.bincount(ytr, minlength=2).tolist(),
              "syn_class_counts": torch.bincount(ytr[~is_real[idx]], minlength=2).tolist()}
    D = Xtr.shape[-1]
    Xva, yva = blob["sets"]["val"]["features"], blob["sets"]["val"]["targets"]

    head = make_head(D)
    n_params = sum(p.numel() for p in head.parameters())
    init_sha = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in head.parameters())).hexdigest()
    if args.init_head:
        head.load_state_dict(torch.load(args.init_head, map_location="cpu", weights_only=False)["head_state_dict"])
        print(f"init_head loaded from {args.init_head}", flush=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(FlipFeatureDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True, num_workers=0)
    steps_per_epoch = len(loader)
    if args.no_dp:
        pe, dp_loader, q, sigma = None, loader, None, None
        print(f"N={N} D={D} head_params={n_params} NON-PRIVATE steps/epoch={steps_per_epoch}", flush=True)
    else:
        pe = PrivacyEngine(accountant="rdp", secure_mode=False)
        head, opt, dp_loader = pe.make_private_with_epsilon(
            module=head, optimizer=opt, data_loader=loader, epochs=args.epochs, target_epsilon=args.epsilon,
            target_delta=args.delta, max_grad_norm=args.max_grad_norm)
        q = dp_loader.sample_rate if hasattr(dp_loader, "sample_rate") else dp_loader.batch_sampler.sample_rate
        sigma = opt.noise_multiplier
        print(f"N={N} D={D} head_params={n_params} q={q:.10f} steps/epoch={steps_per_epoch} sigma={sigma} "
              f"expected_batch_size={opt.expected_batch_size}", flush=True)

    lo, hi = 0.75 * args.epsilon, 1.05 * args.epsilon
    best = {"auprc": 0.0, "loss": float("inf"), "epoch": None}
    trace, n_steps, t0 = [], 0, time.time()
    effective_init_sha = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in head.parameters())).hexdigest()
    for epoch in range(args.epochs):
        head.train()
        _tl, _tn, _tc = 0.0, 0, 0
        for xb, yb in dp_loader:
            opt.zero_grad()
            _logits = head(xb)
            loss = criterion(_logits, yb)
            _tl += float(loss.detach()) * len(yb); _tn += len(yb); _tc += int((_logits.detach().argmax(1) == yb).sum())
            loss.backward()
            # [diagnostic, logging only: no RNG use, no tensor modification]
            if pe is not None:
                _sq = None
                for _p in head.parameters():
                    if getattr(_p, 'grad_sample', None) is not None:
                        _g = _p.grad_sample.reshape(_p.grad_sample.shape[0], -1).pow(2).sum(1)
                        _sq = _g if _sq is None else _sq + _g
                if _sq is not None and len(_sq):
                    _n = _sq.sqrt(); _f = torch.clamp(args.max_grad_norm / (_n + 1e-6), max=1.0)
                    _clipped_sum = None
                    for _p in head.parameters():
                        if getattr(_p, 'grad_sample', None) is not None:
                            _c = torch.einsum('i,i...->...', _f, _p.grad_sample)
                            _clipped_sum = _c.pow(2).sum() if _clipped_sum is None else _clipped_sum + _c.pow(2).sum()
                    _DIAG.append({'epoch': epoch, 'batch_n': int(len(_n)), 'median_norm': float(_n.median()), 'mean_norm': float(_n.mean()),
                                  'frac_clipped': float((_n > args.max_grad_norm).float().mean()), 'clipped_sum_norm': float(_clipped_sum.sqrt()),
                                  'noise_norm_expected': float(opt.noise_multiplier * args.max_grad_norm * np.sqrt(sum(p.numel() for p in head.parameters())))})
            opt.step()
            n_steps += 1
        vloss, vauprc = validate(head, Xva, yva, criterion)
        eps = pe.get_epsilon(delta=args.delta) if pe else None
        eligible = True if pe is None else lo <= eps <= hi
        improved = vauprc > best["auprc"] or (vauprc == best["auprc"] and vloss < best["loss"])
        trace.append({"epoch": epoch, "val_loss": vloss, "val_auprc_benign": vauprc, "epsilon": eps,
                      "eligible": eligible, "steps": n_steps})
        trace[-1].update({'train_loss': _tl / max(_tn, 1), 'train_accuracy': _tc / max(_tn, 1),
                          'accountant_history': list(pe.accountant.history) if pe else [],
                          'accountant_optimizer_updates': sum(h[2] for h in pe.accountant.history) if pe else n_steps})
        _vdir = out / 'validation_epochs'; _vdir.mkdir(exist_ok=True)
        _vp = predict(head, Xva).numpy()
        with open(_vdir / f'epoch_{epoch:03d}.json', 'x') as _vf:
            json.dump({'epoch_0based': epoch, 'positive_class':'benign', 'labels_positive': (yva.numpy()==BEN).astype(int).tolist(),
                       'probability_positive': _vp[:,BEN].tolist()}, _vf)
        json.dump(trace, open(out / 'training_trace.json', 'w'))
        if improved and eligible:
            best = {"auprc": vauprc, "loss": vloss, "epoch": epoch, "epsilon": eps}
            torch.save({"head_state_dict": (head._module if pe else head).state_dict(), "epoch": epoch, "val_auprc_benign": vauprc,
                        "val_loss": vloss, "epsilon": eps}, out / "best_head.tmp")
            os.replace(out / "best_head.tmp", out / "best_head.pth")
        if epoch % 25 == 0 or epoch == args.epochs - 1:
            print(f"ep {epoch} vloss {vloss:.4f} vAUPRCben {vauprc:.4f} eps {eps if eps is None else round(eps, 3)} best_ep {best['epoch']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    full_eps = pe.get_epsilon(delta=args.delta) if pe else None
    # [paper_final 2026-11-11, logging only] keep the final-epoch head; evaluated at the very end of main()
    final_state = {k: v.detach().clone() for k, v in (head._module if pe else head).state_dict().items()}
    torch.save({"head_state_dict": final_state, "epoch": args.epochs - 1, "epsilon": full_eps}, out / "final_head.pth")
    if best["epoch"] is None:
        sys.exit("FAIL: no epsilon-eligible checkpoint (recipe would fall back to final epoch; treated as failure)")

    # reload the selected checkpoint into a fresh head (checkpoint save/reload path is part of every run)
    ck = torch.load(out / "best_head.pth", map_location="cpu", weights_only=False)
    ev = make_head(D); ev.load_state_dict(ck["head_state_dict"])
    rv_loss, rv_auprc = validate(ev, Xva, yva, criterion)
    assert abs(rv_auprc - ck["val_auprc_benign"]) < 1e-9, "reloaded checkpoint does not reproduce val AUPRC"
    run = {'no_dp':args.no_dp, 'init_head':args.init_head, 'arm':args.arm, 'seed':args.seed,
           'target_epsilon':args.epsilon if pe else None, 'delta':args.delta if pe else None,
           'sigma':sigma, 'sample_rate':q, 'max_grad_norm':args.max_grad_norm if pe else None,
           'steps_per_epoch':steps_per_epoch, 'optimizer_steps':n_steps,
           'accountant_history':list(pe.accountant.history) if pe else [],
           'actual_accountant_optimizer_updates':sum(h[2] for h in pe.accountant.history) if pe else n_steps,
           'epochs':args.epochs, 'epsilon_full_run':full_eps,
           'selected_epoch_0based':best['epoch'], 'epsilon_selected':best.get('epsilon'),
           'val_auprc_benign_selected':best['auprc'], 'val_loss_selected':best['loss'],
           'N_train':N, **counts, 'feature_dim':D, 'head_trainable_params':n_params,
           'effective_init_tensor_sha256':effective_init_sha, 'best_head_sha256':sha256(out/'best_head.pth'),
           'features_file':str(Path(args.features).resolve()), 'features_sha256':sha256(args.features),
           'backbone_meta':{k:v for k,v in meta.items() if k!='config'}, 'args':vars(args),
           'torch':torch.__version__, 'opacus':__import__('opacus').__version__,
           'test_evaluation':'DEFERRED_UNTIL_LR_DECISION_LOCK', 'wall_seconds':time.time()-t0}
    json.dump(run,open(out/'training_metadata.json','x'),indent=2)
    json.dump(_DIAG, open(out/'GRADIENT_DIAGNOSTICS.json','x'))
    print('TRAIN_COMPLETE; test evaluation deferred',flush=True)

if __name__ == '__main__':
    main()
