#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: f41954b64472475b7b5db0ed40a969704828a182556d9438f2809cf5c5743c20
"""Test-set features (un-flipped) for the checkpoint study: CBIS-DDSM test (402) and BCDR test (1,106).
DINOv3: from the paper's cached feature file. Swin-T: frozen backbone of the target checkpoints, eval() mode, same
preprocessing as lira_features.py. Check: a saved Swin-T head applied to these features must reproduce its saved
CBIS-DDSM test AUROC (from loss_attack/MIA_LOSS_PER_RUN.csv)."""
import csv, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms, models
from sklearn.metrics import roc_auc_score
M = Path(sys.argv[1]); L = M / 'lira'
DATA = '$MDP_DATA'
DINO_FEATS = '$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt'
SWIN_CK = '$MDP_RESULTS/midl_supervisor_additions_20261120/eps01_runs/swin_Real_eps0.1_lr0.001_seed42/best_model.pth'
torch.set_grad_enabled(False)
TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

blob = torch.load(DINO_FEATS, map_location='cpu', weights_only=False)
names = {}
for k in ('cbis_test', 'bcdr_test'):
    s = blob['sets'][k]; names[k] = [os.path.basename(p) for p in s['relative_paths']]
torch.save({'cbis_X': blob['sets']['cbis_test']['features'], 'cbis_y': blob['sets']['cbis_test']['targets'],
            'bcdr_X': blob['sets']['bcdr_test']['features'], 'bcdr_y': blob['sets']['bcdr_test']['targets'],
            'cbis_names': names['cbis_test'], 'bcdr_names': names['bcdr_test']}, L / 'test_features_dino.pt')
print('dino saved', flush=True)

m = models.swin_t(weights=None); m.head = nn.Sequential(nn.Linear(768, 384), nn.LeakyReLU(0.2), nn.Linear(384, 2))
m.load_state_dict(torch.load(SWIN_CK, map_location='cpu', weights_only=False)['model_state_dict']); m.eval().cuda()
fwd = lambda x: m.flatten(m.avgpool(m.permute(m.norm(m.features(x)))))
out = {}
for k, root in (('cbis', f'{DATA}/cbis-ddsm/test'), ('bcdr', f'{DATA}/bcdr/test')):
    ds = datasets.ImageFolder(root); assert ds.class_to_idx == {'is_benign_false': 0, 'is_benign_true': 1}
    assert [os.path.basename(p) for p, _ in ds.samples] == names[f'{k}_test'], k
    X = []
    for i in range(0, len(ds.samples), 64):
        xb = torch.stack([TF(Image.open(p).convert('RGB')) for p, _ in ds.samples[i:i + 64]]).cuda()
        X.append(fwd(xb).float().cpu())
    out[f'{k}_X'] = torch.cat(X); out[f'{k}_y'] = torch.tensor([t for _, t in ds.samples]); out[f'{k}_names'] = names[f'{k}_test']
torch.save(out, L / 'test_features_swin.pt'); print('swin saved', out['cbis_X'].shape, out['bcdr_X'].shape, flush=True)

# reproduction check on three saved Swin-T heads
for r in csv.DictReader(open(M / 'loss_attack/MIA_LOSS_PER_RUN.csv')):
    if r['backbone'] == 'swin' and r['nonmember_set'] == 'val' and r['seed'] == '42' and r['epsilon'] in ('inf', '0.1', '1') and r['strategy'] == 'Real':
        sd = torch.load(f"{r['run_dir']}/best_model.pth", map_location='cpu', weights_only=False)['model_state_dict']
        h = nn.Sequential(nn.Linear(768, 384), nn.LeakyReLU(0.2), nn.Linear(384, 2))
        h.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('head.')}); h.eval()
        p = torch.softmax(h(out['cbis_X']), 1)[:, 0].numpy()   # malignant = class 0 (is_benign_false)
        a = roc_auc_score((out['cbis_y'].numpy() == 0).astype(int), p)
        print('swin', r['epsilon'], 'Real s42 test AUROC', round(a, 6), 'saved', r['test_auroc_saved'], flush=True)
