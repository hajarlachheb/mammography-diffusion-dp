#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 93df70ba307bdf2dd68ec36dfaca093cac93d1247275f207c61ea63bfc1f366f
"""Run only the frozen focused study, with reproduction gates and validation/test firewall."""
import os,sys,json,time,csv,hashlib,subprocess,threading,traceback,importlib.util,statistics,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score
from opacus.accountants import RDPAccountant
ROOT=Path(__file__).resolve().parent;WS=ROOT.parent.parent
PY='$MDP_PYTHON'
PF=Path('$MDP_RESULTS/paper_final')
PR=Path('$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109')
DATA=Path('$MDP_DATA');FOLD=DATA/'clean_richard_stage1_v1';VAL=DATA/'cbis-ddsm/val'
FREEZE=json.load((ROOT/'SOURCE_FREEZE.json').open());PLAN=json.load((ROOT/'JOBS.json').open())
FEATURE=Path(FREEZE['features']['path']);LOCK=threading.Lock();STATUS={};EVAL=ROOT/'scripts/accepted_evaluator.py'
def now():return time.strftime('%Y-%m-%dT%H:%M:%S%z')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(p,x,exclusive=False):
 p=Path(p)
 if exclusive:
  with p.open('x') as f:json.dump(x,f,indent=2,default=str)
 else:
  tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,indent=2,default=str)+'\n');os.replace(tmp,p)
def log(s):
 with LOCK:
  line=f'{now()} {s}';print(line,flush=True)
  with (ROOT/'logs/controller.log').open('a') as f:f.write(line+'\n')
def status(j,state,**extra):
 with LOCK:
  STATUS[j['id']+('_GATE' if j.get('gate') else '')]={'state':state,'updated':now(),**extra};save(ROOT/'STATUS.json',STATUS)
def preflight():
 assert sha(FEATURE)==FREEZE['features']['sha256']
 for name,info in FREEZE.items():
  if name!='features':assert sha(info['path'])==info['sha256'],name
 manifest=[];sets={};counts={}
 for name,path,want in [('real',FOLD/'real_train',1104),('synthetic',PR/'data/synonly_train',3000),('validation',VAL,192),('cbis_test',DATA/'cbis-ddsm/test',402),('bcdr_test',DATA/'bcdr/test',1106)]:
  fs=sorted(p for p in path.glob('*/*') if p.suffix.lower() in ['.png','.jpg','.jpeg'])
  assert len(fs)==want,(name,len(fs),want)
  counts[name]={c:sum(p.parent.name==c for p in fs) for c in ['is_benign_false','is_benign_true']}
  ids=set()
  for p in fs:
   mm=re.search(r'P_\d+',p.name)
   if mm:ids.add(mm.group())
   # Hash fixed training/validation pool; tests are not read by preflight.
   if name in ['real','synthetic','validation']:manifest.append({'set':name,'path':str(p),'resolved':str(p.resolve()),'sha256':sha(p)})
  sets[name]=ids
 assert counts['synthetic']=={'is_benign_false':1500,'is_benign_true':1500}
 assert all(sets[x] for x in ['real','validation','cbis_test']),sets
 assert not sets['real']&sets['validation'] and not sets['real']&sets['cbis_test'] and not sets['validation']&sets['cbis_test']
 save(ROOT/'checks/POOL_AND_SPLIT_PROVENANCE.json',{'counts':counts,'patient_counts':{k:len(v) for k,v in sets.items()},'train_val_overlap':0,'train_test_overlap':0,'val_test_overlap':0,'features_sha256':sha(FEATURE),'training_validation_files':manifest})
 env=subprocess.run([PY,'-c','import torch,torchvision,opacus,diffusers,sys; print(sys.version); print(torch.__version__,torchvision.__version__,opacus.__version__,diffusers.__version__); print(torch.cuda.is_available())'],capture_output=True,text=True)
 save(ROOT/'checks/ENVIRONMENT.json',{'versions':env.stdout,'stderr':env.stderr,'returncode':env.returncode,'source_hashes':FREEZE});assert env.returncode==0
 log('Preflight passed: fixed pools, counts, SHA provenance, zero CBIS patient overlap, environment')
def gpu():
 while True:
  if (ROOT/'STOP').exists():raise RuntimeError('STOP requested')
  r=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
  available=[(int(l.split(',')[1]),int(l.split(',')[0])) for l in r.stdout.splitlines() if l.strip()]
  for free,i in sorted(available,reverse=True):
   if free>=8000:return i
  log('Swin lane waiting for >=8 GB GPU memory');time.sleep(30)
def command(j):
 out=Path(j['output'])
 if j['backbone']=='dino':
  cmd=[PY,str(ROOT/'scripts/train_dino.py'),'--features',str(FEATURE),'--arm',{'Syn':'synonly','SynNP':'synonly','SynPre':'real','RealNP':'real','MixedNP':'realsyn'}[j['route']],
       '--epsilon',str(j['epsilon'] or 6),'--seed',str(j['seed']),'--out_dir',str(out),'--epochs','300','--batch_size','128','--lr',str(j['lr']),'--threads','4','--expect_n',str(j['expected_n'])]
  if not j['epsilon']:cmd+=['--no_dp']
  if j.get('init_checkpoint'):cmd+=['--init_head',j['init_checkpoint']]
  return cmd,{**os.environ,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','CUDA_VISIBLE_DEVICES':''}
 i=gpu()
 common='--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 --weight_decay 0.00000001 --optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping --richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32'.split()
 cmd=[PY,str(ROOT/'scripts/train_swin.py'),'--experiment_id',j['id'],'--output_dir',str(out),'--seed',str(j['seed']),*common,'--learning_rate','0.00001',
      '--data_path',str(PR/'data/synonly_train' if j['route']=='Syn' else FOLD/'real_train'),'--val_data_path',str(VAL),'--batch_size','128','--enable_dp','--delta','0.0001','--max_grad_norm','1.0','--dp_accountant','rdp','--dp_require_epsilon_near_target_for_selection','--epsilon',str(j['epsilon'])]
 if j['lr']!=1e-5:cmd+=['--lr_override',str(j['lr'])]
 if j.get('init_checkpoint'):cmd+=['--pretrained_checkpoint',j['init_checkpoint'],'--finetune_head_strategy','keep']
 return cmd,{**os.environ,'CUDA_VISIBLE_DEVICES':str(i),'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
def metadata(j):
 d=Path(j['output'])
 if j['backbone']=='dino':
  p=d/('test_metrics.json' if j['reuse'] else 'training_metadata.json');m=json.load(p.open())
  return {'epoch':m['selected_epoch_0based'],'val':m['val_auprc_benign_selected'],'eps_selected':m.get('epsilon_selected'),'eps_full':m.get('epsilon_full_run'),'delta':m.get('delta'),'sigma':m.get('sigma'),'q':m.get('sample_rate'),'steps':m.get('optimizer_steps'),'raw':m}
 t=json.load((d/'training_results.json').open());sel=t['rc_selections']['auprc_gate' if j['epsilon'] else 'auprc_strict'];ep=sel['epoch_index0'];setup=t.get('rc_dp_setup') or {}
 return {'epoch':ep,'val':t['val_auprc'][ep],'eps_selected':t['epsilon'][ep] if j['epsilon'] else None,'eps_full':t['epsilon'][-1] if j['epsilon'] else None,'delta':t['rc_args']['delta'] if j['epsilon'] else None,'sigma':setup.get('noise_multiplier'),'q':setup.get('sample_rate'),'steps':t.get('actual_optimizer_updates',[None])[-1],'raw':t}
def finish_training(j):
 d=Path(j['output']);m=metadata(j)
 if j['backbone']=='swin':
  c=torch.load(d/'best_model.pth',map_location='cpu',weights_only=False);assert not c.get('fallback_final_checkpoint')
  assert c['validation_samples']==192 and c['train_samples']==j['expected_n']
  t=m['raw'];assert t['rc_args']['freeze_backbone'] and t['rc_args']['unfreeze_last_n']==1
  h=torch.load(d/'rc_head_final.pt',map_location='cpu',weights_only=False)
  for k,v in h['head_state_dict'].items():c['model_state_dict'][k]=v
  c['epoch']=h['epoch'];c['epsilon']=h.get('epsilon');c['study_checkpoint_rule']='final_epoch'
  torch.save(c,d/'final_model.pth');del c,h
  history=t['actual_accountant_history'][-1];steps=t['actual_optimizer_updates'][-1]
 else:
  r=m['raw'];assert r['N_train']==j['expected_n'] and r['backbone_meta']['n_trainable_backbone_params']==0
  history=r['accountant_history'];steps=r['actual_accountant_optimizer_updates']
  assert len(json.load((d/'training_trace.json').open()))==300
 assert len(list((d/'validation_epochs').glob('epoch_*.json')))==300
 assert (d/('final_head.pth' if j['backbone']=='dino' else 'final_model.pth')).exists()
 ck=d/('best_head.pth' if j['backbone']=='dino' else 'best_model.pth')
 check={'run_id':j['id'],'selected_epoch_0based':m['epoch'],'selected_validation_benign_auprc':m['val'],'checkpoint_sha256':sha(ck),'head_only':True,'validation_samples':192,'actual_optimizer_updates':steps,'accountant_history':history,'all_300_validation_predictions_saved':True}
 if j['epsilon']:
  ac=RDPAccountant();ac.history=[tuple(x) for x in history];ef=ac.get_epsilon(delta=1e-4)
  expected=7200 if j['route']=='Syn' else 2700
  check.update({'sigma':m['sigma'],'q':m['q'],'epsilon_full_logged':m['eps_full'],'epsilon_full_recomputed':ef,'epsilon_selected':m['eps_selected'],'target_epsilon':j['epsilon'],'delta':1e-4,'actual_updates_match_schedule':steps==expected,'accounting_abs_error':abs(ef-m['eps_full'])})
  assert steps==expected and abs(ef-m['eps_full'])<1e-9 and ef<=j['epsilon']+1e-8
  assert .75*j['epsilon']<=m['eps_selected']<=1.05*j['epsilon']
 save(d/'ACCOUNTING_AND_CONFIG_CHECK.json',check,exclusive=True)
 save(d/'TRAIN_COMPLETE.json',{'time':now(),'metadata':{k:v for k,v in m.items() if k!='raw'},'test_evaluation':'DEFERRED'},exclusive=True)
def train(j):
 d=Path(j['output'])
 if (d/'TRAIN_COMPLETE.json').exists():status(j,'TRAIN_COMPLETE_REUSED_LOCAL');return True
 if d.exists():raise RuntimeError(f'Partial output exists; never overwrite: {d}')
 if j.get('init_checkpoint'):assert Path(j['init_checkpoint']).is_file(),j['init_checkpoint']
 cmd,env=command(j);d.mkdir();cfg={**j,'command':cmd,'environment':{k:env.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTORCH_CUDA_ALLOC_CONF']},'trainer_sha256':sha(cmd[1]),'source_freeze':FREEZE,'started':now()}
 if j.get('init_checkpoint'):cfg['stage1_checkpoint_sha256']=sha(j['init_checkpoint'])
 save(d/'CONFIG.json',cfg,exclusive=True);status(j,'TRAINING',pid=os.getpid(),output=str(d));log('START '+j['id']+(' GATE' if j.get('gate') else ''))
 with (d/'train.log').open('x') as f:r=subprocess.run(cmd,cwd=WS,env=env,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError(f'training exit {r.returncode}; see {d}/train.log')
 finish_training(j);status(j,'TRAIN_COMPLETE',output=str(d));log('TRAIN_COMPLETE '+j['id']);return True
def get_predictions(d,bb,final=False):
 out={}
 if bb=='dino':
  p=d/('final_test_predictions.csv' if final else 'test_predictions.csv')
  for r in csv.DictReader(p.open()):out[(r['dataset'],r['relative_path'])]=(int(r['gt_malignant']),float(r['p_malignant']))
 else:
  if final:d=d/'final_epoch'
  for ds in ['cbis_ddsm','bcdr']:
   for r in csv.DictReader((d/f'predictions_{ds}_test_metrics.csv').open()):out[(ds,r['class_name']+'/'+r['filename'])]=(int(r['malignant_label']),float(r['malignant_probability']))
 return out
def evaluate_dino(j):
 d=Path(j['output']);blob=torch.load(FEATURE,map_location='cpu',weights_only=False)
 spec=importlib.util.spec_from_file_location('study_dino_eval',ROOT/'scripts/train_dino.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);torch.set_num_threads(4)
 for final in [False,True]:
  ck=torch.load(d/('final_head.pth' if final else 'best_head.pth'),map_location='cpu',weights_only=False);head=mod.make_head(384);head.load_state_dict(ck['head_state_dict']);metrics={};rows=[]
  for ds in ['cbis_test','bcdr_test']:
   s=blob['sets'][ds];p=mod.predict(head,s['features']).numpy();y=(s['targets'].numpy()==0).astype(int)
   metrics[ds]={'n':len(y),'n_malignant':int(y.sum()),'auroc':float(roc_auc_score(y,p[:,0])),'auprc_malignant':float(average_precision_score(y,p[:,0])),'positive_class':'malignant'}
   rows += [{'dataset':ds,'relative_path':rp,'gt_malignant':int(t),'p_malignant':float(a[0]),'p_benign':float(a[1])} for rp,t,a in zip(s['relative_paths'],y,p)]
  f=d/('final_test_predictions.csv' if final else 'test_predictions.csv')
  with f.open('x',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  save(d/('final_test_metrics.json' if final else 'test_metrics.json'),{'test':metrics,'checkpoint_epoch_0based':ck['epoch'],'positive_class':'malignant','decision_lock':str(ROOT/'decisions/ALL_DECISIONS_LOCKED.json')},exclusive=True)
def evaluate_swin(j):
 d=Path(j['output']);i=gpu();env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i),'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
 for final in [False,True]:
  target=d/'final_epoch' if final else d;target.mkdir(exist_ok=True)
  ck=d/('final_model.pth' if final else 'best_model.pth')
  cmd=[PY,str(EVAL),'--checkpoint',str(ck),'--test_data_cbis',str(DATA/'cbis-ddsm/test'),'--test_data_bcdr',str(DATA/'bcdr/test'),'--model','swin_t','--device','cuda','--batch_size','128','--normalize_05','--positive_class','both','--save_predictions','--output_file',str(target/'test_metrics.json')]
  with (target/'evaluation.log').open('x') as f:r=subprocess.run(cmd,cwd=WS,env=env,stdout=f,stderr=subprocess.STDOUT)
  assert r.returncode==0,(cmd,r.returncode)
def evaluate(j,gate=False):
 d=Path(j['output'])
 if (d/'EVAL_COMPLETE.json').exists():return
 assert (d/'GATE_FIXED_LR_DECISION.json').exists() if gate else (ROOT/'decisions/ALL_DECISIONS_LOCKED.json').exists()
 log('EVALUATE '+j['id']);(evaluate_dino if j['backbone']=='dino' else evaluate_swin)(j)
 save(d/'EVAL_COMPLETE.json',{'time':now(),'decision_locked_before_evaluation':True},exclusive=True);status(j,'EVALUATED')
def gate(j):
 try:
  train(j);d=Path(j['output']);ref=Path(j['reference']);m=metadata(j)
  save(d/'GATE_FIXED_LR_DECISION.json',{'fixed_before_execution':True,'lr':1e-5,'seed':42,'epsilon':6,'purpose':'reproduction only; not a scientific replicate','selected_validation_epoch':m['epoch'],'created':now()},exclusive=True)
  evaluate(j,gate=True);a=get_predictions(d,j['backbone']);b=get_predictions(ref,j['backbone']);assert a.keys()==b.keys()
  diff=max(abs(a[k][1]-b[k][1]) for k in a);newhist=json.load((d/('training_trace.json' if j['backbone']=='dino' else 'training_results.json')).open());oldhist=json.load((ref/('training_trace.json' if j['backbone']=='dino' else 'training_results.json')).open())
  en=[r['epsilon'] for r in newhist] if isinstance(newhist,list) else newhist['epsilon'];eo=[r['epsilon'] for r in oldhist] if isinstance(oldhist,list) else oldhist['epsilon']
  oldm=json.load((ref/'test_metrics.json').open());epold=oldm.get('selected_epoch_0based',oldm.get('epoch'))
  ok=diff==0 and en==eo and m['epoch']==epold
  result={'backbone':j['backbone'],'reference':str(ref),'max_abs_prediction_difference':diff,'privacy_history_identical':en==eo,'selected_epoch_new_old':[m['epoch'],epold],'PASS':ok,'created':now()}
  save(ROOT/'checks'/f'GATE_{j["backbone"]}.json',result,exclusive=True);log('GATE '+j['backbone']+' '+str(result));status(j,'GATE_PASS' if ok else 'GATE_FAILED')
  return ok
 except Exception as e:
  save(ROOT/'checks'/f'GATE_{j["backbone"]}_FAILURE.json',{'error':str(e),'traceback':traceback.format_exc(),'time':now()},exclusive=True);status(j,'GATE_FAILED',error=str(e));log('GATE FAILED '+j['backbone']+' '+str(e));return False
def safe_train(j):
 try:return train(j)
 except Exception as e:
  status(j,'FAILED',error=str(e));save(Path(j['output'])/'FAILURE.json' if Path(j['output']).is_dir() else ROOT/'checks'/f'{j["id"]}_FAILURE.json',{'error':str(e),'traceback':traceback.format_exc(),'time':now()});log('FAILED '+j['id']+' '+str(e));return False
def branch(bb):
 g=next(g for g in PLAN['gates'] if g['backbone']==bb)
 if not gate(g):
  for j in PLAN['new']:
   if j['backbone']==bb:status(j,'BLOCKED_BY_REPRODUCTION_GATE')
  return False
 js=[j for j in PLAN['new'] if j['backbone']==bb]
 if bb=='dino':
  deps=[j for j in js if j['route']=='SynNP']
  with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(safe_train,deps))
  js=[j for j in js if j['route']!='SynNP']
  with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(safe_train,js))
 else:
  for j in js:safe_train(j)
 return True
def decisions():
 groups={}
 for j in PLAN['new']+PLAN['reuse']:
  if j['route']=='SynNP' and j['backbone']=='swin':continue
  key=(j['backbone'],j['route'],j['epsilon']);groups.setdefault(key,[]).append(j)
 locked=[]
 for (bb,route,e),jobs in groups.items():
  per={};missing=[]
  for j in jobs:
   if not j['reuse'] and not (Path(j['output'])/'TRAIN_COMPLETE.json').exists():missing.append(j['id']);continue
   m=metadata(j);per.setdefault(j['lr'],{})[j['seed']]={'id':j['id'],'validation_benign_auprc':m['val'],'selected_epoch_0based':m['epoch'],'configuration':str(Path(j['output'])/('CONFIG.json' if not j['reuse'] else 'test_metrics.json' if bb=='dino' else 'training_results.json'))}
  needed=[1e-5,1e-4,1e-3,1e-2] if route in ['RealNP','MixedNP'] else [1e-5,1e-3]
  complete=all(lr in per and set(per[lr])=={42,43,44} for lr in needed)
  means={lr:statistics.mean(x['validation_benign_auprc'] for x in per[lr].values()) for lr in needed if lr in per and set(per[lr])=={42,43,44}}
  best=max(sorted(means),key=lambda lr:means[lr]) if complete else None
  d={'backbone':bb,'route':route,'epsilon':e,'candidate_grid':needed,'per_seed':per,'validation_means':means,'selected_lr':best,'complete':complete,'missing':missing,'criterion':'mean selected-checkpoint benign-positive validation AUPRC across seeds42-44; exact LR tie→smallest LR','test_results_used':False,'created':now()}
  p=ROOT/'decisions'/f'{bb}_{route}_eps{e if e else "none"}.json';save(p,d,exclusive=True);locked.append({'path':str(p),'sha256':sha(p),'complete':complete})
 save(ROOT/'decisions/ALL_DECISIONS_LOCKED.json',{'created':now(),'decisions':locked,'test_results_used':False,'main_test_evaluation_started':False},exclusive=True)
 log('All available validation LR decisions locked before main test evaluation')
def main():
 preflight()
 with ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(branch,bb) for bb in ['swin','dino']]
  for f in as_completed(futures):f.result()
 decisions()
 new=[j for j in PLAN['new'] if (Path(j['output'])/'TRAIN_COMPLETE.json').exists()]
 def do_eval(j):
  try:evaluate(j)
  except Exception as e:status(j,'EVALUATION_FAILED',error=str(e));save(Path(j['output'])/'EVALUATION_FAILURE.json',{'error':str(e),'traceback':traceback.format_exc()});log('EVALUATION_FAILED '+j['id']+' '+str(e))
 def lane(bb):
  for j in new:
   if j['backbone']==bb:do_eval(j)
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lane,['swin','dino']))
 save(ROOT/'EXECUTION_FINISHED.json',{'time':now(),'new_runs_planned':75,'new_runs_train_complete':len(new),'new_runs_evaluated':sum((Path(j['output'])/'EVAL_COMPLETE.json').exists() for j in new),'status':STATUS},exclusive=True)
 log('Execution finished; exporting analysis')
 export=ROOT/'export_results.py'
 if export.exists():
  with (ROOT/'logs/export.log').open('x') as f:r=subprocess.run([PY,str(export)],cwd=WS,stdout=f,stderr=subprocess.STDOUT)
  log('Export return code '+str(r.returncode))
if __name__=='__main__':
 try:main()
 except BaseException as e:
  save(ROOT/'CONTROLLER_FAILURE.json',{'error':str(e),'traceback':traceback.format_exc(),'time':now()});raise
