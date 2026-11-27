#!/usr/bin/env python3
"""DINOv3 features for the 3,000 VinDr-Mammo mass crops (R3a filler pool), same extractor/preprocessing as the accepted
cache (midl_dinov3_lambda_ablation_v1/scripts/dinov3_extract_features.py: official ViT-S/16, CLS, Resize 224, Norm 0.5, 4 flip variants).
Output blob = accepted cache with train_realsyn's 3,000 CC-NET rows REPLACED by the 3,000 VinDr rows (prefix syn__vindr__),
so the frozen train_dino.py '--arm synonly' trains on VinDr only. Real/val/test sets are copied unchanged (asserted).
Gate first: re-extract 64 accepted training images (32 real, 32 CC-NET) and require max|diff| <= 1e-4 vs the cache."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import sys, os, json, importlib.util, hashlib, torch, tempfile
from pathlib import Path
EXT = str(Path(__file__).resolve().parent) + '/dinov3_extract_features.py'
ACC = str(MDP.LEGACY_RESULTS) + '/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt'
VINDR = str(MDP.RESULTS) + '/paper_final/eps1_reviewer_controls/data/r3a_filler_patches'
OUT = Path(sys.argv[1]); DEV = sys.argv[2] if len(sys.argv) > 2 else 'cuda'
assert not OUT.exists()
spec = importlib.util.spec_from_file_location('ext', EXT); X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
class A: smoke_random_init = False
model, meta = X.load_backbone(A()); model.to(DEV)
acc = torch.load(ACC, map_location='cpu', weights_only=False); tr = acc['sets']['train_realsyn']
# ---- gate
real_i = [i for i, p in enumerate(tr['relative_paths']) if os.path.basename(p).startswith('real__')][:32]
syn_i = [i for i, p in enumerate(tr['relative_paths']) if os.path.basename(p).startswith('syn__')][:32]
with tempfile.TemporaryDirectory() as td:
    for i in real_i + syn_i:
        rp = tr['relative_paths'][i]; (Path(td) / os.path.dirname(rp)).mkdir(parents=True, exist_ok=True)
        os.symlink(tr['link_targets'][i], Path(td) / rp)
    g = X.extract(model, td, 4, DEV, 64)
idx = {p: k for k, p in enumerate(g['relative_paths'])}
diff = max((g['features'][idx[tr['relative_paths'][i]]] - tr['features'][i]).abs().max().item() for i in real_i + syn_i)
gate = {'n_images': 64, 'device': DEV, 'max_abs_feature_diff_vs_cache': diff, 'tolerance': 1e-4, 'PASS': diff <= 1e-4}
print(json.dumps(gate), flush=True)
(OUT.parent / 'VINDR_DINO_EXTRACTOR_GATE.json').write_text(json.dumps(gate, indent=2))
if not gate['PASS']: sys.exit('extractor gate FAILED')
# ---- VinDr extraction
v = X.extract(model, VINDR, 4, DEV, 64)
assert v['class_to_idx'] == tr['class_to_idx'] == {'is_benign_false': 0, 'is_benign_true': 1}
assert len(v['targets']) == 3000 and int((v['targets'] == 0).sum()) == 1500
keep = [i for i, p in enumerate(tr['relative_paths']) if os.path.basename(p).startswith('real__')]
assert len(keep) == 1104
vrp = [os.path.join(os.path.dirname(p), 'syn__vindr__' + os.path.basename(p)) for p in v['relative_paths']]
new_tr = {'features': torch.cat([tr['features'][keep], v['features']]), 'targets': torch.cat([tr['targets'][keep], v['targets']]),
          'relative_paths': [tr['relative_paths'][i] for i in keep] + vrp,
          'link_targets': [tr['link_targets'][i] for i in keep] + v['link_targets'],
          'class_to_idx': tr['class_to_idx'], 'root': 'accepted real rows + ' + VINDR, 'n_variants': 4}
blob = {'meta': {**acc['meta'], 'q345_note': 'train_realsyn = accepted 1,104 real rows + 3,000 VinDr crops (syn__vindr__*) replacing CC-NET; '
                 'val/cbis_test/bcdr_test copied from accepted cache', 'accepted_cache_sha256': hashlib.sha256(open(ACC, 'rb').read()).hexdigest(),
                 'vindr_extract_device': DEV}, 'sets': {'train_realsyn': new_tr, **{k: acc['sets'][k] for k in ('val', 'cbis_test', 'bcdr_test')}}}
tmp = OUT.with_suffix('.tmp'); torch.save(blob, tmp); os.replace(tmp, OUT)
print('sha256', hashlib.sha256(open(OUT, 'rb').read()).hexdigest())
