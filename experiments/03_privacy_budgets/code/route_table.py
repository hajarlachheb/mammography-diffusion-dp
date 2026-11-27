# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 758a91ccfcf006ccfb8321edb9afd42bb0869bff5222b9556d5c33ea95f7a771
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import sys,json,csv,re,hashlib,shutil,collections,zipfile
from pathlib import Path
import numpy as np
from scipy.stats import t
ROOT=Path('$MDP_WORKSPACE');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'analysis/midl_reviewer_controls_20261109/scripts'))
from rc_stats import load_swin_preds,load_dino_preds,patient_of
from rc_stats_fast import metrics,paired_bootstrap_all
PF=Path('$MDP_RESULTS/paper_final');SEEDS=[42,43,44];B=1000

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def dump(n,x):(OUT/n).write_text(json.dumps(x,indent=2))
def write(n,rows):
 if not rows:(OUT/n).write_text('');return
 with (OUT/n).open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def evidence(p):
 p=Path(p);d=OUT/'evidence'/p.name;d.parent.mkdir(exist_ok=True);shutil.copy2(p,d)
 return {'path':str(p),'sha256':sha(p),'archived':str(d.relative_to(OUT))}

def paired():
 sources=[];inventory=[];missing=[];runs={}
 droot=PF/'eps1_followup/EXPORT_eps1_followup_20261113'
 decisions={('swin',1):droot/'LANE_A_SWIN_EPS1/BEST_LR.json',('swin',6):PF/'task1_lr_check/T1_BEST_LR_PER_ARM.json',('swin',60):PF/'lr_tuning_extension/launcher/P2B_DECISION_eps60.json',('dino',1):droot/'LANE_B_DINOV3_EPS1/BEST_LR.json',('dino',6):ROOT/'analysis/midl_lr_tuning_extension_20261112_final/P1_DINOV3/P1_DINOV3_BEST_LR.json',('dino',60):droot/'LANE_D_DINOV3_EPS60/BEST_LR.json'}
 for p in decisions.values():sources.append(evidence(p))
 syn=ROOT/'analysis/table1_completion_study_20261114'
 sources += [evidence(syn/'swin_synpre_only/DECISIONS_LOCKED.json'),evidence(syn/'exports/dinov3_first_20261114/DINO_DECISIONS_LOCKED.json')]
 for bb in ['swin','dino']:
  for eps in [1,6,60]:
   choice=json.loads(decisions[bb,eps].read_text())['best_lr']
   for route in ['Real-only','Augmentation','SynPre+RealFT']:
    lr=float(choice['Real' if route=='Real-only' else 'Mixed']) if route!='SynPre+RealFT' else .001
    if route=='SynPre+RealFT':
     dec=json.loads((syn/('swin_synpre_only/DECISIONS_LOCKED.json' if bb=='swin' else 'exports/dinov3_first_20261114/DINO_DECISIONS_LOCKED.json')).read_text())['decisions']
     assert next(x['selected_lr'] for x in dec if x['epsilon']==eps and (bb=='swin' or x['route']=='SynPre'))==lr
    assert lr==.001,(bb,eps,route,lr)
    for seed in SEEDS:
     if route=='SynPre+RealFT':
      plan=json.loads((syn/'JOBS.json').read_text());job=next(j for a in plan.values() if isinstance(a,list) for j in a if isinstance(j,dict) and j.get('backbone')==bb and j.get('route')=='SynPre' and j.get('epsilon')==eps and j.get('lr')==lr and j.get('seed')==seed);d=Path(job['output'])
     elif bb=='swin':
      arm='Real' if route=='Real-only' else 'Mixed'
      if eps==6:d=PF/'task1_lr_check/runs'/f'{arm}_lr1e-3_eps6_seed{seed}'
      elif eps==1:
       dec=json.loads(decisions[bb,eps].read_text())['launcher_decisions']['DECISION_A1_best_lr.json'];d=Path(next(p for p in dec['val_sources'][arm+'@1e-3'] if p.endswith('seed'+str(seed))))
      else:d=PF/'lr_tuning_extension/swin_runs'/f'{arm}_eps60_lr1e-3_seed{seed}'
     else:
      arm='real' if route=='Real-only' else 'realsyn';parent={1:'eps1_followup/dinov3_runs',6:'lr_tuning_extension/dinov3_runs',60:'eps1_followup/dinov3_eps60_runs'}[eps]
      d=PF/parent/f'DINOV3_{arm}_eps{eps}_lr1e-3_seed{seed}'
     required=[d/'test_metrics.json']+([d/'test_predictions.csv',d/'best_head.pth'] if bb=='dino' else [d/f'predictions_{ds}_test_metrics.csv' for ds in ['cbis_ddsm','bcdr']]+[d/'best_model.pth'])
     absent=[str(p) for p in required if not p.exists()]
     if absent:missing.append({'backbone':bb,'epsilon':eps,'route':route,'seed':seed,'files':';'.join(absent)});continue
     for p in required:
      inventory.append({'backbone':bb,'epsilon':eps,'route':route,'seed':seed,'lr':lr,'role':p.name,'path':str(p),'sha256':sha(p),'selection':'validation-selected best; no test-based selection'})
     tm=json.loads((d/'test_metrics.json').read_text())
     for ds in ['cbis_ddsm','bcdr']:
      pred=(load_dino_preds if bb=='dino' else load_swin_preds)(d,ds)
      assert len(pred)==(402 if ds=='cbis_ddsm' else 1106)
      assert all(np.isfinite(p) and 0<=p<=1 and y==int(k.startswith('is_benign_false/')) for k,(y,p) in pred.items())
      mm=metrics([pred[k][0] for k in sorted(pred)],[pred[k][1] for k in sorted(pred)])
      if bb=='swin':stored=tm['datasets'][ds]['malignant'];assert abs(mm['auroc']-stored['auc_roc'])<1e-9 and abs(mm['auprc_mal']-stored['auc_prc'])<1e-9
      else:
       key='cbis_test' if ds=='cbis_ddsm' else 'bcdr_test'
       stored=tm['test'][key];assert abs(mm['auroc']-stored['auroc'])<1e-9 and abs(mm['auprc_mal']-stored['auprc_malignant'])<1e-9
      runs[bb,eps,route,seed,ds]=pred
 write('PREDICTION_AND_CHECKPOINT_PROVENANCE.csv',inventory);write('MISSING_PREDICTIONS.csv',missing);write('SELECTION_SOURCES.csv',sources)
 def prior(name):
  return list(csv.DictReader((OUT/name).open())) if (OUT/name).exists() else []
 per=prior('PER_SEED_METRICS.csv');conditions=prior('CONDITION_METRICS.csv');contrasts=prior('PAIRED_CONTRASTS.csv');groups=prior('ALIGNMENT_AND_GROUPING.csv')
 for bb in ['swin','dino']:
  for eps in [1,6,60]:
   for ds in ['cbis_ddsm','bcdr']:
    if len([r for r in contrasts if r['backbone']==bb and int(r['epsilon'])==eps and r['dataset']==ds])==6:continue
    seeds=[s for s in SEEDS if all((bb,eps,r,s,ds) in runs for r in ['Real-only','Augmentation','SynPre+RealFT'])]
    if not seeds:continue
    ref=runs[bb,eps,'Real-only',seeds[0],ds];keys=sorted(ref);y=np.array([ref[k][0] for k in keys]);patient=np.array([patient_of(k) for k in keys]);assert all(patient!=np.array(keys))
    groups.append({'backbone':bb,'epsilon':eps,'dataset':ds,'images':len(keys),'groups':len(set(patient)),'common_seeds':str(seeds),'grouping':'CBIS patient IDs' if ds=='cbis_ddsm' else 'reconstructed filename BCDR numeric ID; possible D01/D02 ID collisions; not fully cross-checked'})
    pts={}
    for route in ['Real-only','Augmentation','SynPre+RealFT']:
     pts[route]=[]
     for s in seeds:
      p=runs[bb,eps,route,s,ds];assert sorted(p)==keys and [p[k][0] for k in keys]==y.tolist()
      mm=metrics(y,[p[k][1] for k in keys]);pts[route].append(mm)
      per.append({'backbone':bb,'epsilon':eps,'dataset':ds,'route':route,'seed':s,**{m:mm[m] for m in ['auroc','auprc_mal']}})
     for m in ['auroc','auprc_mal']:
      v=np.array([p[m] for p in pts[route]]);conditions.append({'backbone':bb,'epsilon':eps,'dataset':ds,'route':route,'metric':m,'common_seeds':str(seeds),'n_seeds':len(seeds),'mean':v.mean(),'seed_sd_ddof1':v.std(ddof=1)})
    for a,b in [('Augmentation','Real-only'),('SynPre+RealFT','Real-only'),('SynPre+RealFT','Augmentation')]:
     aa=[runs[bb,eps,a,s,ds] for s in seeds];bbp=[runs[bb,eps,b,s,ds] for s in seeds]
     boot=paired_bootstrap_all(keys,aa,bbp,B=B,seed=20261109,cluster=True)
     image=paired_bootstrap_all(keys,aa,bbp,B=B,seed=20261109,cluster=False) if ds=='bcdr' else None
     for m in ['auroc','auprc_mal']:
      dif=np.array([x[m]-z[m] for x,z in zip(pts[a],pts[b])]);mean,lo,hi,n=boot[m];assert abs(mean-dif.mean())<1e-12
      sd=dif.std(ddof=1);half=t.ppf(.975,len(seeds)-1)*sd/np.sqrt(len(seeds))
      contrasts.append({'backbone':bb,'epsilon':eps,'dataset':ds,'contrast':a+' minus '+b,'metric':m,'common_seeds':str(seeds),'n_seeds':len(seeds),'difference':mean,'patient_group_ci95_lo':lo,'patient_group_ci95_hi':hi,'seed_paired_difference_sd_ddof1':sd,'seed_t95_lo':mean-half,'seed_t95_hi':mean+half,'per_seed_differences':json.dumps(dict(zip(map(str,seeds),dif.tolist()))),'bootstrap_B':B,'valid_bootstrap':n,'bootstrap_seed':20261109,'bcdr_image_sensitivity_lo':image[m][1] if image else '', 'bcdr_image_sensitivity_hi':image[m][2] if image else ''})
     write('PAIRED_CONTRASTS.csv',contrasts);print('DONE',bb,eps,ds,a,b,flush=True)
 write('PER_SEED_METRICS.csv',per);write('CONDITION_METRICS.csv',conditions);write('ALIGNMENT_AND_GROUPING.csv',groups)
 dump('PAIRED_VALIDATION.json',{'computed_contrasts':len(contrasts),'missing_runs':missing,'selected_only':True,'common_seeds':SEEDS,'identical_images_and_labels':True,'metrics_verified_against_saved_json':True,'bootstrap_source':'rc_stats_fast.paired_bootstrap_all; accepted LR-extension protocol B=1000 seed=20261109; 95% percentile intervals; same patient draws across seeds/models; no seed resampling'})
 print('PAIRED COMPLETE',flush=True)

if __name__=='__main__':paired()
