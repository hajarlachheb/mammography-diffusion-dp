#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 2cef18af858a8c434fa4c6cebcf500e5f50ebb268b8d8e4e07957a579aa7905d
"""Features for LiRA shadow training: 4 H/V-flip variants (v = 2*vflip + hflip) of every image, frozen backbone in eval().
pool = 1,104 real CBIS-DDSM training patches (target members) followed by the 192 validation patches (target
non-members); syn = the 3,000 CC-NET patches (for Mixed shadows).
DINOv3: training and synthetic variants are taken from the cached feature file of the paper; the validation variants
are extracted with the same official code, weights and preprocessing, and variant 0 is checked against the cached
un-flipped validation features. Swin-T: the frozen ImageNet backbone of the target checkpoints (identical in all of
them), eval() mode. Documented deviation: the Swin-T recipe ran the frozen backbone in train() mode (stochastic depth),
the shadows use eval()-mode features.
"""
import hashlib, os, subprocess, sys
from pathlib import Path
import torch, torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms, models
import torchvision.transforms.functional as TF

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
DATA = '$MDP_DATA'
DINO_FEATS = '$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt'
DINO_HOME = '$MDP_DINOV3_HOME'
SWIN_CK = '$MDP_RESULTS/midl_supervisor_additions_20261120/eps01_runs/swin_Real_eps0.1_lr0.001_seed42/best_model.pth'
torch.set_grad_enabled(False)
RESIZE = transforms.Resize((224, 224))
TAIL = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

def variants(img):
    img = RESIZE(img); out = []
    for v in range(4):
        x = img
        if v & 1: x = TF.hflip(x)
        if v & 2: x = TF.vflip(x)
        out.append(TAIL(x))
    return out

def run(fwd, paths, dev, batch=64):
    X, buf = [], []
    for p in paths:
        with open(p, 'rb') as f:
            buf.extend(variants(Image.open(f).convert('RGB')))
        if len(buf) >= batch:
            X.append(fwd(torch.stack(buf).to(dev)).float().cpu()); buf.clear()
    if buf:
        X.append(fwd(torch.stack(buf).to(dev)).float().cpu())
    X = torch.cat(X); return X.view(len(paths), 4, X.shape[-1])

def folder(root, keep=None):
    ds = datasets.ImageFolder(root); assert ds.class_to_idx == {'is_benign_false': 0, 'is_benign_true': 1}
    s = [(p, t) for p, t in ds.samples if keep is None or keep(os.path.basename(p))]
    return [p for p, _ in s], torch.tensor([t for _, t in s]), [os.path.basename(p) for p, _ in s]

tr_p, tr_y, tr_n = folder(f'{DATA}/clean_richard_stage1_v1/real_train')
va_p, va_y, va_n = folder(f'{DATA}/cbis-ddsm/val')
sy_p, sy_y, sy_n = folder(f'{DATA}/clean_richard_stage1_v1/realsyn_train', keep=lambda b: b.startswith('syn__'))
assert len(tr_p) == 1104 and len(va_p) == 192 and len(sy_p) == 3000
member = torch.cat([torch.ones(1104, dtype=torch.bool), torch.zeros(192, dtype=torch.bool)])
names = tr_n + va_n

# ---------------- Swin-T
dev = 'cuda'
if (OUT / 'features_swin.pt').exists():
    print('swin features exist, skipping', flush=True)
m = models.swin_t(weights=None); m.head = nn.Sequential(nn.Linear(768, 384), nn.LeakyReLU(0.2), nn.Linear(384, 2))
m.load_state_dict(torch.load(SWIN_CK, map_location='cpu', weights_only=False)['model_state_dict']); m.eval().to(dev)
fwd = lambda x: m.flatten(m.avgpool(m.permute(m.norm(m.features(x)))))
sw = {'pool_X': torch.cat([run(fwd, tr_p, dev), run(fwd, va_p, dev)]), 'pool_y': torch.cat([tr_y, va_y]),
      'pool_names': names, 'pool_member': member, 'syn_X': run(fwd, sy_p, dev), 'syn_y': sy_y, 'syn_names': sy_n,
      'note': 'Swin-T frozen backbone, eval(); 4 flip variants v=2*vflip+hflip'}
torch.save(sw, OUT / 'features_swin.pt'); print('swin', sw['pool_X'].shape, sw['syn_X'].shape, flush=True)
del m; torch.cuda.empty_cache()

# ---------------- DINOv3
code = f'{DINO_HOME}/dinov3_repo'
commit = subprocess.check_output(['git', '-C', code, 'rev-parse', 'HEAD'], text=True).strip()
assert commit == '6876159a11b4df116f30f667f8c9888617df0751', commit
w = f'{DINO_HOME}/dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
assert hashlib.sha256(Path(w).read_bytes()).hexdigest() == '08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d'
sys.path.insert(0, code)
from dinov3.hub.backbones import dinov3_vits16
dm = dinov3_vits16(pretrained=True, weights=w).eval()
torch.set_num_threads(8)
va_X = run(lambda x: dm(x), va_p, 'cpu')
blob = torch.load(DINO_FEATS, map_location='cpu', weights_only=False)
cv = blob['sets']['val']; assert [os.path.basename(p) for p in cv['relative_paths']] == va_n
diff = (va_X[:, 0] - cv['features']).abs().max().item(); print('dino val variant-0 max abs diff vs cached:', diff, flush=True)
assert diff < 1e-3, diff
tr = blob['sets']['train_realsyn']; bn = [os.path.basename(p) for p in tr['relative_paths']]
pos = {b: i for i, b in enumerate(bn)}
ti = [pos[n if n.startswith('real__') else 'real__' + n] for n in tr_n]; si = [pos[n] for n in sy_n]
assert torch.equal(tr['targets'][ti], tr_y) and torch.equal(tr['targets'][si], sy_y)
di = {'pool_X': torch.cat([tr['features'][ti], va_X]), 'pool_y': torch.cat([tr_y, va_y]), 'pool_names': names,
      'pool_member': member, 'syn_X': tr['features'][si], 'syn_y': sy_y, 'syn_names': sy_n,
      'val_variant0_max_abs_diff_vs_cached': diff, 'note': 'DINOv3 ViT-S/16 CLS, eval(); train/syn from the paper cache'}
torch.save(di, OUT / 'features_dino.pt'); print('dino', di['pool_X'].shape, di['syn_X'].shape, flush=True)
