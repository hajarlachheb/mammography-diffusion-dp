#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: c81753765287c25439de3b2cffd7b52b7ae95871f941cc47af947979c92f50d4
"""Freeze the focused study manifest and instrument copies of accepted trainers."""
from pathlib import Path
import json,hashlib,difflib,csv,sys
ROOT=Path(__file__).resolve().parent
WS=ROOT.parent.parent
PF=Path('$MDP_RESULTS/paper_final')
RC=WS/'analysis/midl_reviewer_controls_20261109/scripts'
PR=Path('$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109')
FEATURE=Path('$MDP_LEGACY_RESULTS/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
assert not (ROOT/'JOBS.json').exists(),'Plan already frozen; do not overwrite'
for n in ['scripts','runs','gates','decisions','checks','logs','exports']:(ROOT/n).mkdir(parents=True,exist_ok=True)
sources={'swin':RC/'train_classifier_rc.py','dino':PF/'task5_dinov3_missing_arms/scripts/dinov3_train_head_arms.py','evaluator':WS/'src/evaluation/evaluate_classifier.py'}
for k,p in sources.items():(ROOT/'scripts'/('accepted_'+k+'.py')).write_bytes(p.read_bytes())
J=[];REUSE=[]
def rid(bb,route,e,lr,s):return f'{bb}_{route}_eps{e if e is not None else "none"}_lr{lr:g}_seed{s}'
def existing(bb,route,e,lr,s):
 if bb=='swin':
  if lr==1e-5:
   name={'SynNP':f'SYNONLY_NP_seed{s}','Syn':f'SYNONLY_DP_eps6_seed{s}','SynPre':f'SYNPRE_DPFT_eps6_seed{s}'}[route]
   return PR/'runs'/name
  return PF/'lr_tuning_extension/swin_runs'/({'SynNP':'SynOnlyNP_epsnone','Syn':'SynOnlyDP_eps6','SynPre':'SynPreDPFT_eps6'}[route]+f'_lr1e-3_seed{s}')
 return PF/'task5_dinov3_missing_arms/runs'/({'SynNP':f'DINOV3_SYNONLY_NP_seed{s}','Syn':f'DINOV3_SYNONLY_DP_eps6_seed{s}','SynPre':f'DINOV3_SYNPRE_DPFT_eps6_seed{s}','RealNP':f'DINOV3_A_INF_seed{s}','MixedNP':f'DINOV3_C_INF_seed{s}'}[route])
def record(bb,route,e,lr,s,reuse=False,gate=False):
 out=existing(bb,route,e,lr,s) if reuse else ROOT/('gates' if gate else 'runs')/rid(bb,route,e,lr,s)
 x={'id':rid(bb,route,e,lr,s),'backbone':bb,'route':route,'epsilon':e,'lr':lr,'seed':s,'output':str(out),'reuse':reuse,'gate':gate,'dependency':None,'delta':1e-4 if e else None,'epochs':300,'batch_size':128,'frozen_backbone':True,'trainable':'classification head only','validation_images':192,'expected_n':3000 if route in ['Syn','SynNP'] else 4104 if route=='MixedNP' else 1104}
 if route=='SynPre':
  dep=rid(bb,'SynNP',None,lr,s);x['dependency']=dep
  x['init_checkpoint']=str((existing(bb,'SynNP',None,lr,s) if bb=='swin' or lr==1e-5 else ROOT/'runs'/dep)/('best_model.pth' if bb=='swin' else 'best_head.pth'))
 if reuse:
  assert (out/'test_metrics.json').is_file(),out
  assert (out/('best_model.pth' if bb=='swin' else 'best_head.pth')).is_file(),out
  REUSE.append(x)
 else:J.append(x)
 return x
for bb in ['swin','dino']:
 for route in ['Syn','SynPre']:
  for e in [1,60]:
   for lr in [1e-5,1e-3]:
    for s in [42,43,44]:record(bb,route,e,lr,s)
for route in ['Syn','SynPre']:
 for s in [42,43,44]:record('dino',route,6,1e-3,s)
for route in ['RealNP','MixedNP']:
 for lr in [1e-4,1e-3,1e-2]:
  for s in [42,43,44]:record('dino',route,None,lr,s)
for s in [42,43,44]:record('dino','SynNP',None,1e-3,s)
for bb in ['swin','dino']:
 for route in ['SynNP','Syn','SynPre']:
  for lr in ([1e-5,1e-3] if bb=='swin' else [1e-5]):
   for s in [42,43,44]:record(bb,route,None if route=='SynNP' else 6,lr,s,reuse=True)
for route in ['RealNP','MixedNP']:
 for s in [42,43,44]:record('dino',route,None,1e-5,s,reuse=True)
assert len(J)==75 and len(REUSE)==33
G=[]
for bb in ['swin','dino']:
 g=record(bb,'Syn',6,1e-5,42,gate=True);g['reference']=str(existing(bb,'Syn',6,1e-5,42));G.append(g)
J=[j for j in J if not j['gate']]
dump(ROOT/'JOBS.json',{'new':J,'reuse':REUSE,'gates':G,'new_scientific_runs':75,'reproduction_gates':2})
dump(ROOT/'SOURCE_FREEZE.json',{k:{'path':str(p),'sha256':sha(p)} for k,p in sources.items()}|{'features':{'path':str(FEATURE),'sha256':sha(FEATURE)}})

# Swin: accepted training mathematics untouched; add validation predictions, epoch snapshots,
# and the actual accountant history. All logging uses existing forward outputs, no RNG draws.
s=sources['swin'].read_text();orig=s
s=s.replace("_RC['last_val'] = {'auroc':", "_RC['validation_labels'] = all_labels\n        _RC['validation_probs'] = all_probs\n        _RC['last_val'] = {'auroc':",1)
needle="        results['rc_selections'] = _RC['_rc_best']"
assert s.count(needle)==1
s=s.replace(needle,needle+'''
        # Focused-study logging only: no forward pass, optimizer change or random draw.
        _study_out = Path(args.output_dir)
        _study_val = {'epoch_0based': epoch, 'positive_class': args.validation_positive_class,
                      'labels_positive': np.asarray(_RC['validation_labels']).tolist(), 'probability_positive': np.asarray(_RC['validation_probs']).tolist()}
        _study_vdir = _study_out / 'validation_epochs'; _study_vdir.mkdir(exist_ok=True)
        with open(_study_vdir / f'epoch_{epoch:03d}.json', 'x') as _f: json.dump(_study_val, _f)
        if args.enable_dp:
            _study_history = privacy_engine.accountant.history
            results.setdefault('actual_accountant_history', []).append(list(_study_history))
            results.setdefault('actual_optimizer_updates', []).append(sum(int(_h[2]) for _h in _study_history))
        with open(_study_out / 'training_history_progress.json', 'w') as _f: json.dump(results, _f)
''',1)
(ROOT/'scripts/train_swin.py').write_text(s)
(ROOT/'scripts/SWIN_LOGGING_ONLY.diff').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),fromfile=str(sources['swin']),tofile='train_swin.py')))

# DINO: retain accepted loop/selection/RNG. Replace automatic test evaluation by a validation-only
# completion record. Test evaluation is a separate, decision-locked command in this study.
s=sources['dino'].read_text();orig=s
s=s.replace('("train_realsyn", "val", "cbis_test", "bcdr_test")','("train_realsyn", "val")',1)
s=s.replace('    trace, n_steps, t0 = [], 0, time.time()', '    trace, n_steps, t0 = [], 0, time.time()\n    effective_init_sha = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in head.parameters())).hexdigest()')
s=s.replace('        head.train()\n        for xb, yb in dp_loader:', '        head.train()\n        _tl, _tn, _tc = 0.0, 0, 0\n        for xb, yb in dp_loader:')
s=s.replace('            loss = criterion(head(xb), yb)','            _logits = head(xb)\n            loss = criterion(_logits, yb)\n            _tl += float(loss.detach()) * len(yb); _tn += len(yb); _tc += int((_logits.detach().argmax(1) == yb).sum())',1)
s=s.replace('        if improved and eligible:', '''        trace[-1].update({'train_loss': _tl / max(_tn, 1), 'train_accuracy': _tc / max(_tn, 1),
                          'accountant_history': list(pe.accountant.history) if pe else [],
                          'accountant_optimizer_updates': sum(h[2] for h in pe.accountant.history) if pe else n_steps})
        _vdir = out / 'validation_epochs'; _vdir.mkdir(exist_ok=True)
        _vp = predict(head, Xva).numpy()
        with open(_vdir / f'epoch_{epoch:03d}.json', 'x') as _vf:
            json.dump({'epoch_0based': epoch, 'positive_class':'benign', 'labels_positive': (yva.numpy()==BEN).astype(int).tolist(),
                       'probability_positive': _vp[:,BEN].tolist()}, _vf)
        json.dump(trace, open(out / 'training_trace.json', 'w'))
        if improved and eligible:''',1)
cut=s.index('    metrics, rows = {}, []')
s=s[:cut]+'''    run = {'no_dp':args.no_dp, 'init_head':args.init_head, 'arm':args.arm, 'seed':args.seed,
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
    print('TRAIN_COMPLETE; test evaluation deferred',flush=True)

if __name__ == '__main__':
    main()
'''
(ROOT/'scripts/train_dino.py').write_text(s)
(ROOT/'scripts/DINO_LOGGING_AND_TEST_DEFERRAL.diff').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),fromfile=str(sources['dino']),tofile='train_dino.py')))
for p in [ROOT/'scripts/train_swin.py',ROOT/'scripts/train_dino.py']:compile(p.read_text(),str(p),'exec')
dump(ROOT/'INSTRUMENTED_HASHES.json',{p.name:sha(p) for p in (ROOT/'scripts').glob('*.py')})

plan='''# Focused Table 1 completion study

## Exact count

75 new scientific runs plus 2 mandatory reproduction gates = 77 training executions.
33 verified existing runs are reused. No ten-seed extension and no lambda/delta/alpha sweeps.

| Block | Jobs | Count |
|---|---|---:|
| Eight missing settings | Swin-T/DINOv3 × Syn/SynPre+RealFT × epsilon 1/60 × LR 1e-5/1e-3 × seeds42/43/44 | 48 |
| DINOv3 epsilon6 extension | Syn/SynPre+RealFT × LR1e-3 × three seeds | 6 |
| DINOv3 non-private Real/Mixed | LR1e-4/1e-3/1e-2 × three seeds × two routes | 18 |
| DINOv3 non-private Syn | LR1e-3 × three seeds | 3 |
| Reproduction gates, not scientific replicates | Accepted epsilon6 Syn seed42 LR1e-5, once per backbone/trainer | 2 |

JOBS.json is the exact job list, with immutable output paths and stage-one dependencies.

## Protocol and dependencies

Official CBIS validation192, patient-disjoint train/validation/test; real train1104; CBIS test402,
BCDR test1106. Fixed CC-NET synthetic3000 (1500 malignant,1500 benign). Frozen backbones:
Swin-T ImageNet with 768→384→2 ref_mlp head (296066 parameters); DINOv3 frozen ViT-S/16 CLS
features with384→192→2 head (74306 parameters). The accepted optimizers, preprocessing,
flips, label smoothing0.1, weight decay1e-8, logical batch128 and300 epochs are unchanged.
Swin executes its frozen backbone in training mode as accepted (stochastic depth retained);
DINOv3 uses its accepted four cached flip variants, CPU FP32 and four threads.

DP: delta1e-4, C1, Poisson q1/24 for Syn (7200 updates), q1/9 for real fine-tuning
(2700 updates). Opacus RDP make_private_with_epsilon calibrates sigma independently per
schedule and target. Log actual accountant history and optimizer updates, selected epsilon
and full-run epsilon. Existing research secure_mode=False is preserved, not silently changed.

SynPre: inspect accepted task5 DINO trainer init_head and accepted Swin LR launcher
requirement_met/run_job. Both choose the best eligible validation checkpoint of SAME-SEED,
SAME-LR NON-PRIVATE synthetic head training; fine-tuning keeps that head and uses a fresh
optimizer. Pretraining LR is matched to each candidate fine-tuning LR, not independently
test-selected. Reuse all six Swin starting checkpoints and three DINO1e-5 checkpoints.
Train DINO1e-3 SynNP first (three already-counted jobs); all DINO1e-3 SynPre jobs depend on them.
Retain starting-checkpoint hashes and before-fine-tuning metrics in final evidence.

## Selection and test firewall

Checkpoint: max benign-positive validation AUPRC, exact tie→lower validation loss;
DP epochs must have epsilon within[0.75,1.05]×target. No fallback final selection is accepted.
For each backbone/route/privacy setting choose LR by mean selected validation AUPRC across
seeds42–44. If LR means tie exactly, retain the first/smallest LR in the sorted grid and report
the tie explicitly. Candidate grids: missing epsilon1/60 routes and synthetic epsilon6 routes
{1e-5,1e-3}; non-private DINO Real/Mixed {1e-5,1e-4,1e-3,1e-2}; DINO SynNP {1e-5,1e-3}.
Write immutable, hashed decision JSONs before any main-run test evaluation. All75 jobs train
and validate only. The accepted DINO script is copied with its automatic test evaluation
removed; optimizer/selection math is retained. Swin already has training-only main().
New test scores are not read by decision code. Gate fixed-LR decisions are written separately
before gate evaluation; gate scores serve only reproduction checks.

## Gates, resources and failure handling

One gate per copied accepted trainer. Require bit-identical selected predictions to accepted
epsilon6 Syn seed42 and identical selected epoch/privacy history; inspect tensor equality too.
If either gate fails, stop that backbone branch, preserve failure evidence and investigate;
do not silently change hyperparameters. The other valid branch may proceed independently.
CPU DINO jobs and one GPU Swin lane can run concurrently. Swin waits for at least8GB free
on an L40S and never kills another user's process. Use only the new study output directory.
Failed/partial output is retained and never overwritten; no automatic retries counted as seeds.

## Artifacts and analysis

Save full configs, code hashes, dataset/feature provenance, per-epoch training/validation
metrics and predictions, actual accounting traces, selected/final checkpoints and eventual
selected/final test predictions. Retain on server; review ZIP carries metadata, CSVs, scripts,
decisions, manifests, gates, failures and artifact paths. Report malignant-positive AUROC/AP,
full-precision per-seed results and mean±sample SD(ddof1). Pair only matched seeds/settings;
seed t intervals are separate from paired patient-bootstrap intervals. Reuse accepted CBIS
patient IDs and reconstructed BCDR groups; bootstrap1000 draws, seed20261109, preserve
BCDR grouping limitations. No end-to-end/patient-level DP claim: generator and synthetic
pretraining are non-private, and validation selection is outside the classifier accountant.
'''
(ROOT/'RUN_PLAN.md').write_text(plan)
print(json.dumps({'root':str(ROOT),'scientific':len(J),'gates':len(G),'reuse':len(REUSE),'plan_sha256':sha(ROOT/'RUN_PLAN.md')},indent=2))
