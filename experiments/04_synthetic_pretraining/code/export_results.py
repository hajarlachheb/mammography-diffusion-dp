#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: b848f006247b9c86c82c8c9ef672ffa40c1721e043deb28f08b06c2cb7e7b2c9
"""Verify and export this focused study, preserving partial/failure evidence."""
import sys,json,csv,hashlib,statistics,collections,zipfile,shutil,re,math,os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score,average_precision_score
from opacus.accountants import RDPAccountant
ROOT=Path(__file__).resolve().parent;WS=ROOT.parent.parent
sys.path.insert(0,str(ROOT));import run_study as common
PLAN=common.PLAN
PRECHECK='--existing-only-check' in sys.argv
if PRECHECK:PLAN={**PLAN,'new':[]}
OUT=ROOT/'exports'/(('existing_only_precheck_' if PRECHECK else 'review_')+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'));OUT.mkdir(exist_ok=False)
def dump(p,x):p.write_text(json.dumps(x,indent=2,default=str)+'\n')
def sha(p):return common.sha(p)
def csvout(n,rs):
 fields=list(dict.fromkeys(k for r in rs for k in r)) or ['status']
 with (OUT/n).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rs)
def dskeys(bb):return [('cbis_ddsm','cbis_test' if bb=='dino' else 'cbis_ddsm'),('bcdr','bcdr_test' if bb=='dino' else 'bcdr')]
def current_metrics(j,final):
 d=Path(j['output']);bb=j['backbone'];pd=d
 if bb=='dino':f=d/('final_test_metrics.json' if final else 'test_metrics.json')
 elif not final:f=d/'test_metrics.json'
 else:
  f=d/'final_epoch/test_metrics.json';pd=d/'final_epoch'
  if not f.exists() and (d/'test_metrics_final.json').exists():f=d/'test_metrics_final.json';pd=d/'final_epoch'
  if not f.exists() and j['reuse']:
   fn={'Syn':f'SYNONLY_DP_eps6_seed{j["seed"]}','SynPre':f'SYNPRE_DPFT_eps6_seed{j["seed"]}','SynNP':f'SYNONLY_NP_seed{j["seed"]}'}[j['route']]
   pd=common.PF/'task2_predictions_final_epoch/final_epoch'/fn;f=pd/'test_metrics.json'
 if not f.exists():return None
 x=json.load(f.open());m={}
 for dst,src in dskeys(bb):
  z=x['test'][src] if bb=='dino' else x['datasets'][src]['malignant']
  m[dst+'_auroc']=z['auroc' if bb=='dino' else 'auc_roc'];m[dst+'_auprc_malignant']=z['auprc_malignant' if bb=='dino' else 'auc_prc']
 if bb=='dino':pred=common.get_predictions(d,bb,final)
 else:pred=common.get_predictions(pd,bb,False)
 errors=[]
 for dst,src in dskeys(bb):
  keys=sorted(k for k in pred if k[0]==src);y=[pred[k][0] for k in keys];p=[pred[k][1] for k in keys]
  assert len(keys)==(402 if dst=='cbis_ddsm' else 1106)
  errors += [abs(roc_auc_score(y,p)-m[dst+'_auroc']),abs(average_precision_score(y,p)-m[dst+'_auprc_malignant'])]
 assert max(errors)<1e-9,(j['id'],final,max(errors))
 return m,pred,str(f),max(errors)
INV=[];ROWS=[];VALID=[];FAIL=[];PRED={};METS=['cbis_ddsm_auroc','cbis_ddsm_auprc_malignant','bcdr_auroc','bcdr_auprc_malignant']
for j in PLAN['new']+PLAN['reuse']:
 d=Path(j['output']);row={**j,'dependency':j.get('dependency'),'stage1_checkpoint':j.get('init_checkpoint',''),'status':'not_started'}
 if j['reuse']:row['status']='reused_existing'
 elif (d/'EVAL_COMPLETE.json').exists():row['status']='completed'
 elif (d/'TRAIN_COMPLETE.json').exists():row['status']='trained_evaluation_incomplete'
 elif (d/'FAILURE.json').exists():row['status']='failed'
 elif d.exists():row['status']='incomplete'
 if not j['reuse'] and (ROOT/'checks'/f'GATE_{j["backbone"]}_FAILURE.json').exists():row['status']='blocked_by_failed_reproduction_gate'
 if not j['reuse'] and (ROOT/'STATUS.json').exists():
  st=json.load((ROOT/'STATUS.json').open()).get(j['id'],{}).get('state')
  if st in ['BLOCKED_BY_REPRODUCTION_GATE','FAILED','EVALUATION_FAILED']:row['status']=st.lower()
 INV.append(row)
 if row['status'] not in ['completed','reused_existing']:
  FAIL.append({'run_id':j['id'],'backbone':j['backbone'],'route':j['route'],'epsilon':j['epsilon'],'lr':j['lr'],'seed':j['seed'],'status':row['status'],'artifacts':str(d)});continue
 try:
  m=common.metadata(j);raw=m['raw']
  ck=d/('best_head.pth' if j['backbone']=='dino' else 'best_model.pth')
  trace=json.load((d/('training_trace.json' if j['backbone']=='dino' else 'training_results.json')).open())
  # Replay the accepted checkpoint comparison, including exact loss tie-break.
  if isinstance(trace,list):history=[(r['epoch'],r['val_auprc_benign'],r['val_loss'],r['epsilon']) for r in trace]
  else:history=[(i,v,trace['val_loss'][i],trace['epsilon'][i] if j['epsilon'] else None) for i,v in enumerate(trace['val_auprc'])]
  elig=[x for x in history if not j['epsilon'] or .75*j['epsilon']<=x[3]<=1.05*j['epsilon']]
  best=max(elig,key=lambda x:(x[1],-x[2]));assert best[0]==m['epoch'],(j['id'],best,m['epoch'])
  selected_accounting_error=None;selected_actual_updates=None
  if j['epsilon'] and not j['reuse']:
   hs=trace[m['epoch']]['accountant_history'] if isinstance(trace,list) else trace['actual_accountant_history'][m['epoch']]
   ac=RDPAccountant();ac.history=[tuple(x) for x in hs]
   selected_accounting_error=abs(ac.get_epsilon(delta=1e-4)-m['eps_selected']);selected_actual_updates=sum(x[2] for x in hs)
   assert selected_accounting_error<1e-9
  r={'run_id':j['id'],'accepted_existing_id':d.name if j['reuse'] else '', 'backbone':j['backbone'],'route':j['route'],'classifier_dp':bool(j['epsilon']),
     'epsilon_target':j['epsilon'],'epsilon_selected':m['eps_selected'],'epsilon_full_run':m['eps_full'],'delta':m['delta'],'sigma':m['sigma'],'q':m['q'],
     'learning_rate':j['lr'],'seed':j['seed'],'validation_images':192,'trainable_components':'classification head only; backbone frozen',
     'selected_epoch_1based':m['epoch']+1,'selected_validation_benign_auprc':m['val'],'selection_rule':'max validation benign AUPRC; exact tie lower validation loss; DP epsilon window[0.75,1.05]×target',
     'run_directory':str(d),'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'configuration':str(d/('CONFIG.json' if not j['reuse'] else 'test_metrics.json' if j['backbone']=='dino' else 'training_results.json')),
     'history_path':str(d/('training_trace.json' if j['backbone']=='dino' else 'training_results.json')),'source_kind':'verified_existing' if j['reuse'] else 'new_completion_run',
     'stage1_checkpoint':j.get('init_checkpoint',''),'stage1_non_private':j['route']=='SynPre','epochs':300,'actual_optimizer_updates':m['steps'],'selected_actual_optimizer_updates':selected_actual_updates,'selected_accounting_abs_error':selected_accounting_error,'malignant_positive':True}
  for final in [False,True]:
   got=current_metrics(j,final)
   if got:
    mm,pp,fp,err=got;r.update({k+('_final_epoch' if final else ''):v for k,v in mm.items()});r['final_metrics_path' if final else 'selected_metrics_path']=fp;r['final_prediction_max_error' if final else 'selected_prediction_max_error']=err;PRED[(j['id'],final)]=pp
  assert all(k in r for k in METS)
  if j['route']=='SynPre':
   dep=next(x for x in PLAN['new']+PLAN['reuse'] if x['id']==j['dependency']);bm=current_metrics(dep,False)
   assert bm is not None
   r.update({'before_realft_'+k:v for k,v in bm[0].items()});r['stage1_checkpoint_sha256']=sha(j['init_checkpoint']);r['stage1_lr']=dep['lr'];r['stage1_seed']=dep['seed'];r['stage1_selection_rule']='max benign-positive validation AUPRC; exact tie lower validation loss; non-private'
  VALID.append({'run_id':j['id'],'checkpoint_selection_replay':True,'metrics_reproduce_from_saved_malignant_predictions':True,'frozen_backbone':True,'validation_images':192,'actual_accounting_check':str(d/'ACCOUNTING_AND_CONFIG_CHECK.json') if not j['reuse'] else 'existing accepted audit','PASS':True})
  ROWS.append(r)
 except Exception as e:FAIL.append({'run_id':j['id'],'status':'verification_failed','error':str(e),'artifacts':str(d)});VALID.append({'run_id':j['id'],'PASS':False,'error':str(e)})

SUMMARY=[];GR=collections.defaultdict(list)
for r in ROWS:
 k=tuple(r[x] for x in ['backbone','route','epsilon_target','delta','sigma','learning_rate']);GR[k].append(r)
for k,rs in GR.items():
 assert len({r['seed'] for r in rs})==len(rs)
 for final in [False,True]:
  suffix='_final_epoch' if final else ''
  if not all(all(m+suffix in r for m in METS) for r in rs):continue
  s=dict(zip(['backbone','route','epsilon_target','delta','sigma','learning_rate'],k));s.update({'checkpoint':'final_epoch' if final else 'selected','n_seeds':len(rs),'seeds':','.join(str(r['seed']) for r in sorted(rs,key=lambda r:r['seed'])),'sd':'sample ddof=1'})
  decision=ROOT/'decisions'/f'{k[0]}_{k[1]}_eps{k[2] if k[2] else "none"}.json'
  s['validation_selected_lr']=False
  if decision.exists():s['validation_selected_lr']=json.load(decision.open()).get('selected_lr')==k[-1];s['lr_decision_path']=str(decision)
  for m in METS:
   vs=[r[m+suffix] for r in rs];mu=statistics.mean(vs);sd=statistics.stdev(vs) if len(vs)>1 else None;s[m+'_mean']=mu;s[m+'_sample_sd']=sd;s[m+'_manuscript']=f'{mu:.3f} ± {sd:.3f}' if sd is not None else f'{mu:.3f} (n=1)'
  SUMMARY.append(s)

# Exact matched-seed contrasts: SynPre versus Syn at the same epsilon/LR; pretrained head
# versus its fine-tuned model; LR effect within the same backbone/route/epsilon. Bootstrap
# resamples fixed test patients, not training seeds. Keep seed t95 in separate columns.
def patient(key,bb):
 rel=key[1];m=re.search(r'P_\d+',rel)
 if m:return m.group()
 m=re.search(r'patientbcdr__([^_]+)',rel)
 if m:return 'BCDR_'+m.group(1)
 raise ValueError('No accepted patient/group ID in '+rel)
CON=[]
def contrast(label,aa,bb,final=False):
 if PRECHECK:return
 amap={r['seed']:r for r in aa};bmap={r['seed']:r for r in bb};seeds=sorted(amap.keys()&bmap.keys())
 if len(seeds)!=3:return
 if any((amap[s]['run_id'],final) not in PRED or (bmap[s]['run_id'],final) not in PRED for s in seeds):return
 for ds,source in dskeys(aa[0]['backbone']):
  pa=[PRED[(amap[s]['run_id'],final)] for s in seeds];pb=[PRED[(bmap[s]['run_id'],final)] for s in seeds]
  keys=sorted(k for k in pa[0] if k[0]==source)
  assert all(set(keys)=={k for k in p if k[0]==source} for p in pa+pb)
  y=np.array([pa[0][k][0] for k in keys]);A=np.array([[p[k][1] for k in keys] for p in pa]);B=np.array([[p[k][1] for k in keys] for p in pb])
  pats=np.array([patient(k,aa[0]['backbone']) for k in keys]);up=np.unique(pats);groups=[np.flatnonzero(pats==p) for p in up]
  def stat(idx):
   return np.array([[roc_auc_score(y[idx],A[s,idx])-roc_auc_score(y[idx],B[s,idx]),average_precision_score(y[idx],A[s,idx])-average_precision_score(y[idx],B[s,idx])] for s in range(3)])
  point=stat(np.arange(len(y)));rng=np.random.default_rng(20261109);boots=[]
  for _ in range(1000):
   ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
   if len(np.unique(y[ix]))==2:boots.append(stat(ix).mean(0))
  bs=np.array(boots)
  for mi,m in enumerate(['auroc','auprc_malignant']):
   dif=point[:,mi];mu=float(dif.mean());sd=float(dif.std(ddof=1));hw=float(student_t.ppf(.975,2))*sd/math.sqrt(3)
   CON.append({'contrast':label,'backbone':aa[0]['backbone'],'dataset':ds,'metric':m,'checkpoint':'final_epoch' if final else 'selected','n_paired_seeds':3,'seeds':','.join(map(str,seeds)),'a_run_ids':'|'.join(amap[s]['run_id'] for s in seeds),'b_run_ids':'|'.join(bmap[s]['run_id'] for s in seeds),'mean_paired_difference':mu,'sample_sd_seed_differences':sd,'seed_t95_low':mu-hw,'seed_t95_high':mu+hw,'test_patient_boot95_low':float(np.percentile(bs[:,mi],2.5)),'test_patient_boot95_high':float(np.percentile(bs[:,mi],97.5)),'test_bootstrap_draws':len(bs),'bootstrap_rng_seed':20261109,'bootstrap_unit':'CBIS patient' if ds=='cbis_ddsm' else 'reconstructed BCDR patient group','group_count':len(groups),'grouping_limitation':'' if ds=='cbis_ddsm' else 'BCDR filename-derived grouping; only partly cross-checked against original metadata; distinct from training-seed uncertainty'})
for bb in ['swin','dino']:
 for eps in [1,6,60]:
  for lr in [1e-5,1e-3]:
   a=[r for r in ROWS if r['backbone']==bb and r['route']=='SynPre' and r['epsilon_target']==eps and r['learning_rate']==lr]
   b=[r for r in ROWS if r['backbone']==bb and r['route']=='Syn' and r['epsilon_target']==eps and r['learning_rate']==lr]
   for final in [False,True]:contrast(f'SynPre minus Syn; epsilon={eps},lr={lr}',a,b,final) if a and b else None
 for route in ['Syn','SynPre','SynNP','RealNP','MixedNP']:
  for eps in ([1,6,60] if route in ['Syn','SynPre'] else [None]):
   a=[r for r in ROWS if r['backbone']==bb and r['route']==route and r['epsilon_target']==eps and r['learning_rate']==1e-3]
   b=[r for r in ROWS if r['backbone']==bb and r['route']==route and r['epsilon_target']==eps and r['learning_rate']==1e-5]
   if a and b:contrast(f'LR1e-3 minus LR1e-5; route={route},epsilon={eps}',a,b)

csvout('RUN_INVENTORY.csv',INV);csvout('CONFIG_VALIDATION.csv',VALID);csvout('VERIFIED_PER_RUN.csv',ROWS);csvout('TABLE_READY_SUMMARY.csv',SUMMARY);csvout('PAIRED_CONTRASTS.csv',CON);csvout('MISSING_FAILED_INCOMPLETE_RESULTS.csv',FAIL)
MAN=[]
for folder in ['scripts','decisions','checks']:
 for p in (ROOT/folder).rglob('*'):
  if not p.is_file() or p.suffix in ['.pyc'] or p.stat().st_size>3000000:continue
  # Do not export training/validation patient-level provenance lists; hashes/aggregate counts suffice.
  dest=OUT/folder/p.relative_to(ROOT/folder);dest.parent.mkdir(parents=True,exist_ok=True)
  if p.name=='POOL_AND_SPLIT_PROVENANCE.json':
   j=json.load(p.open());j.pop('training_validation_files',None);j['complete_provenance_retained_on_server']=str(p);dump(dest,j)
  else:shutil.copyfile(p,dest)
  MAN.append({'source_path':str(p),'export_path':str(dest.relative_to(OUT)),'sha256':sha(dest),'bytes':dest.stat().st_size})
for p in [ROOT/'RUN_PLAN.md',ROOT/'JOBS.json',ROOT/'SOURCE_FREEZE.json',ROOT/'EXECUTION_FINISHED.json',ROOT/'STATUS.json',ROOT/'run_study.py',ROOT/'prepare_study.py',Path(__file__)]:
 if p.exists():shutil.copyfile(p,OUT/p.name);MAN.append({'source_path':str(p),'export_path':p.name,'sha256':sha(OUT/p.name),'bytes':p.stat().st_size})
for j in PLAN['new']:
 d=Path(j['output'])
 for name in ['CONFIG.json','ACCOUNTING_AND_CONFIG_CHECK.json','TRAIN_COMPLETE.json','FAILURE.json','EVALUATION_FAILURE.json','training_metadata.json']:
  p=d/name
  if p.exists():
   dest=OUT/'per_run_records'/j['id']/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest);MAN.append({'source_path':str(p),'export_path':str(dest.relative_to(OUT)),'sha256':sha(dest),'bytes':dest.stat().st_size})
csvout('SOURCE_MANIFEST.csv',MAN)
report=f'''# Focused Table 1 completion study

New scientific runs planned:75; reproduction gates:2; reused scientific runs:33.
Verified exported per-seed rows:{len(ROWS)}. Missing/failed/incomplete/verification failures:{len(FAIL)}.
All main-run LR decision JSONs were written before new main-run CBIS/BCDR test evaluation.

RUN_PLAN.md describes the exact jobs, protocol, dependencies and test firewall. RUN_INVENTORY.csv
retains each scientific run once, with reused runs identified. CONFIG_VALIDATION.csv independently
replays checkpoint selection and saved malignant-positive AUROC/AP. ACCOUNTING_AND_CONFIG_CHECK
records contain actual accountant update histories, sigma/q and recomputed full-run epsilon.

TABLE_READY_SUMMARY.csv provides full-precision mean and sample SD(ddof1), three-decimal strings,
and separate selected/final checkpoints. Learning rates marked selected are chosen by three-seed
mean benign-positive validation AUPRC. PAIRED_CONTRASTS.csv pairs the same training seeds and
settings. Student-t seed intervals and patient-cluster test bootstrap intervals are separate.
CBIS grouping uses original P_xxxxx IDs; BCDR uses reconstructed filename groups, only partly
verified against original metadata. Bootstrap1000 draws, RNG20261109; all images of each selected
patient/group retained. No seed is counted twice and no10-seed extension was performed.

SynPre starts from the same-seed, same-LR non-private synthetic checkpoint selected on validation.
VERIFIED_PER_RUN includes starting-checkpoint identity and before-real-fine-tuning scores.
The classifier DP accountant does not protect the non-private CC-NET generator or synthetic
pretraining and excludes non-private validation selection. No end-to-end or patient-level DP claim.

Complete checkpoints, per-epoch validation predictions, test predictions, histories and logs remain
under {ROOT}. This review ZIP contains the evidence records and absolute artifact paths, rather
than duplicating large weights or patient-level prediction tables. Failures are never substituted
with another epsilon, LR or validation protocol. See MISSING_FAILED_INCOMPLETE_RESULTS.csv.
'''
(OUT/'REPORT.md').write_text(report)
dump(OUT/'VALIDATION.json',{'all_source_hashes_match':all(sha(OUT/m['export_path'])==m['sha256'] for m in MAN),'verified_rows':len(ROWS),'missing_or_failed':len(FAIL),'decisions_lock_exists':(ROOT/'decisions/ALL_DECISIONS_LOCKED.json').exists(),'new_training_not_started_by_exporter':True})
csvout('PACKAGE_MANIFEST.csv',[{'path':str(p.relative_to(OUT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in OUT.rglob('*') if p.is_file()])
zp=OUT.with_suffix('.zip')
with zipfile.ZipFile(zp,'x',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.rglob('*'):
  if p.is_file():z.write(p,str(Path(OUT.name)/p.relative_to(OUT)))
with zipfile.ZipFile(zp) as z:assert z.testzip() is None
published=None
if not PRECHECK:
 published=ROOT/'TABLE1_COMPLETION_REVIEW.zip'
 with published.open('xb') as target,zp.open('rb') as source:shutil.copyfileobj(source,target)
 if not (ROOT/'REPORT.md').exists():shutil.copyfile(OUT/'REPORT.md',ROOT/'REPORT.md')
save_path=ROOT/('checks/EXPORT_EXISTING_ONLY_PRECHECK.json' if PRECHECK else 'LATEST_EXPORT.json');dump(save_path,{'zip':str(zp),'published_zip':str(published) if published else None,'export':str(OUT),'verified_rows':len(ROWS),'failures':len(FAIL),'existing_only_precheck':PRECHECK})
print(json.dumps({'zip':str(zp),'verified_rows':len(ROWS),'failures':FAIL},indent=2))
