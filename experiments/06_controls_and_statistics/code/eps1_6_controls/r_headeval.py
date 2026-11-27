#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 2143e5faf9815407f7a17ed20d06b5276c90ea275fbaa7dc1ecdfe08a37e5300
"""Head-only evaluation on cached frozen-backbone features (no training). The Swin-T backbone is frozen and identical in every run
(checked per call), so a stored head (rc_head_*.pt) applied to eval-mode backbone features equals the accepted evaluator's output for
that head. Validated against stored evaluator predictions (see validate()). Features are cached privately; nothing here is exported."""
import sys, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torchvision import datasets, transforms
BASE = '$MDP_WORKSPACE'
sys.path.insert(0, BASE + '/src/evaluation')
CACHE = Path('$MDP_RESULTS/paper_final/eps1_reviewer_controls/private/feature_cache')
FOLDERS = {'cbis_ddsm': '$MDP_DATA/cbis-ddsm/test', 'bcdr': '$MDP_DATA/bcdr/test',
           'val': '$MDP_DATA/cbis-ddsm/val', 'train': '$MDP_DATA/clean_richard_stage1_v1/real_train'}
REF = '$MDP_RESULTS/paper_final/lr_tuning_extension/swin_runs/Real_eps1_lr1e-3_seed42/best_model.pth'
_BB = {}


def features(name, device='cuda'):
    """-> (feat float32 [n, 768] on device, labels (class index), relkeys 'class/filename')"""
    f = CACHE / f'{name}.pt'
    if f.exists():
        d = torch.load(f, map_location=device, weights_only=False); return d['feat'], d['labels'], d['keys']
    from evaluate_classifier import load_model
    model, _ = load_model(REF, 'swin_t', device)
    model.head = nn.Identity(); model.eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])   # = evaluator transform
    ds = datasets.ImageFolder(FOLDERS[name], transform=tf)
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=False, num_workers=4)
    out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(model(x.to(device)))
    feat = torch.cat(out); keys = [Path(p).parent.name + '/' + Path(p).name for p, _ in ds.samples]
    CACHE.mkdir(parents=True, exist_ok=True); torch.save({'feat': feat.cpu(), 'labels': torch.tensor(ds.targets), 'keys': keys}, f)
    return feat, torch.tensor(ds.targets), keys


def backbone_sha(ckpt):
    import hashlib
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)['model_state_dict']; h = hashlib.sha256()
    for k in sorted(sd):
        if not k.startswith('head.'):
            h.update(k.encode()); h.update(sd[k].numpy().tobytes())
    return h.hexdigest()


def head_logits(head_sd, feat):
    w0, b0, w2, b2 = (head_sd[k].to(feat.device).float() for k in ('head.0.weight', 'head.0.bias', 'head.2.weight', 'head.2.bias'))
    return torch.nn.functional.leaky_relu(feat @ w0.T + b0, 0.2) @ w2.T + b2


def predict(head_sd, name):
    """-> dict relkey -> (y_malignant, p_malignant, p_benign); class index 0 = is_benign_false = malignant"""
    feat, lab, keys = features(name)
    with torch.no_grad():
        lg = head_logits(head_sd, feat); p = torch.softmax(lg, 1).cpu().numpy()
    return {k: (int(lab[i] == 0), float(p[i, 0]), float(p[i, 1])) for i, k in enumerate(keys)}, lg.cpu()


def load_head(run_dir, which):
    """which: 'best' (head of best_model.pth) or a rc_head_<which>.pt name"""
    run_dir = Path(run_dir)
    if which == 'best':
        ck = torch.load(run_dir / 'best_model.pth', map_location='cpu', weights_only=False)
        return {k: v for k, v in ck['model_state_dict'].items() if k.startswith('head.')}, ck['epoch']
    h = torch.load(run_dir / f'rc_head_{which}.pt', map_location='cpu', weights_only=False)
    return h['head_state_dict'], h['epoch']


def validate(run_dir):
    """max |p_cached_head - p_stored_evaluator| for the selected and the final head of an accepted run"""
    sys.path.insert(0, BASE + '/analysis/midl_reviewer_controls_20261109/scripts')
    from rc_stats import load_swin_preds
    out = {}
    for which, sub in (('best', ''), ('final', 'final_epoch')):
        sd, _ = load_head(run_dir, which)
        for ds in ('cbis_ddsm', 'bcdr'):
            mine, _ = predict(sd, ds); ref = load_swin_preds(Path(run_dir) / sub, ds)
            assert sorted(mine) == sorted(ref)
            out[f'{which}/{ds}'] = max(abs(mine[k][1] - ref[k][1]) for k in ref)
    return out


if __name__ == '__main__':
    print(json.dumps(validate(sys.argv[1]), indent=1)); print('backbone sha', backbone_sha(REF)[:16], backbone_sha(str(Path(sys.argv[1]) / 'best_model.pth'))[:16])
