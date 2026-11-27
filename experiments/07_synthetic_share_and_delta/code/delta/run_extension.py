#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 40bf6b4716e111937ba39121787030df887ca4539e5f2753b09541081ecc1775
"""Isolated, resumable extension using the accepted trainer and evaluator unchanged."""
import os, sys, json, time, subprocess, hashlib, importlib.util,fcntl,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parents[1]
PY=sys.executable
spec=importlib.util.spec_from_file_location('accepted', BASE/'analysis/midl_delta_ablation_20261112/scripts/delta_gpu_launcher.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.ROOT=ROOT; m.L=ROOT/'launcher'; m.LOG=m.L/'launcher.log'; m.STOP=m.L/'STOP'; m.RUNS=ROOT/'runs'
m.DTAG.update({.01:'1e-2',.1:'1e-1'})
for p in (m.L,m.RUNS): p.mkdir(exist_ok=True)

def dump(rows,name):
 import csv
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with open(ROOT/name,'w') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def status(stage,**kw):
 obj=dict(stage=stage,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),pid=os.getpid(),**kw)
 tmp=ROOT/'STATUS.json.tmp';tmp.write_text(json.dumps(obj,indent=2));tmp.replace(ROOT/'STATUS.json')
 print(json.dumps(obj),flush=True)

def prepare():
 from opacus.accountants.utils import get_noise_multiplier
 from opacus.accountants import RDPAccountant
 rows=[]
 for arm in ('Real','Mixed','RealMatched'):
  spe=9 if arm=='Real' else 33
  for d in (1e-7,1e-6,1e-5,1e-4,.01,.1):
   row=dict(arm=arm,delta=d,target_epsilon=6,q=1/spe,updates=300*spe,epochs=300)
   try:
    sigma=get_noise_multiplier(target_epsilon=6,target_delta=d,sample_rate=1/spe,epochs=300,accountant='rdp')
    a=RDPAccountant(); a.history=[(sigma,1/spe,spe*300)]
    row.update(sigma=sigma,achieved_epsilon=a.get_epsilon(d),status='supported')
   except Exception as e: row.update(status='unsupported',cause=repr(e))
   rows.append(row)
 dump(rows,'DELTA_NOISE_CALIBRATION.csv')
 paths=[Path(m.TRAINER),Path(m.EVAL),Path(__file__),BASE/'analysis/midl_delta_ablation_20261112/scripts/delta_gpu_launcher.py']
 frozen=json.loads((ROOT/'SOURCE_HASHES.json').read_text())
 for p in [Path(m.TRAINER),Path(m.EVAL),paths[-1]]:
  assert hashlib.sha256(p.read_bytes()).hexdigest()==frozen[str(p)],f'Accepted training/evaluation source changed: {p}'
 data=json.loads((ROOT/'DATA_FREEZE.json').read_text())
 assert hashlib.sha256(Path(data['manifest_path']).read_bytes()).hexdigest()==data['manifest_sha256']
 paths.append(Path(__file__).parent/'analyze_extension.py')
 (ROOT/'REPAIR_SOURCE_HASHES_20261117.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
 return rows

def gpu():
 while not m.STOP.exists():
  states=m.gpu_state()
  # Accepted launcher allows co-residency with >=8 GB free; reserve >=12 GB here.
  for i,g in sorted(states.items(),key=lambda kv:-kv[1]['free']):
   if g['free']>=12000 and not g['sisa']: return i
  time.sleep(30)
 raise RuntimeError('STOP requested')

def g_uuid(i):
 return subprocess.check_output(['nvidia-smi',f'--id={i}','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()

def nonprivate(arm,seed,g):
 out=m.RUNS/f'{arm}_NONPRIVATE_lr1e-3_seed{seed}'; out.mkdir(exist_ok=True)
 if (out/'test_metrics.json').exists() and all((out/f'predictions_{ds}_test_metrics.csv').exists() for ds in ['cbis_ddsm','bcdr']): return
 if (out/'best_model.pth').exists() and not (out/'training_results.json').exists(): raise RuntimeError(f'Partial nonprivate training requires review; checkpoint preserved: {out}')
 data,bs,_=m.ARMS[arm]
 cmd=[PY,m.TRAINER,'--experiment_id',out.name,'--output_dir',str(out),'--seed',str(seed),*m.COMMON_NO_LR,'--learning_rate','0.00001','--lr_override','0.001',*data,'--batch_size',str(bs),'--no_dp']
 env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','PYTHONUNBUFFERED':'1'}
 status('TRAINING_NONPRIVATE',arm=arm,seed=seed,gpu=g,output=str(out))
 if not (out/'training_results.json').exists():
  (out/'job.json').write_text(json.dumps(dict(cmd=cmd,arm=arm,seed=seed,privacy='NONPRIVATE',delta=None,epsilon=None),indent=2))
  with open(out/'train.log','a') as f: subprocess.run(cmd,cwd=BASE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 tr=json.loads((out/'training_results.json').read_text())
 assert len(tr['train_loss'])==300 and tr['rc_args']['no_dp'] and not tr['rc_args']['enable_dp'] and tr['rc_dp_setup'] is None
 status('EVALUATING_NONPRIVATE',arm=arm,seed=seed,gpu=g,output=str(out))
 cmd=[PY,m.EVAL,'--test_data_cbis',m.CBIS,'--test_data_bcdr',m.BCDR,'--model','swin_t','--device','cuda','--batch_size','128','--normalize_05','--positive_class','both','--save_predictions','--checkpoint',str(out/'best_model.pth'),'--output_file',str(out/'test_metrics.json')]
 with open(out/'eval.log','w') as f: subprocess.run(cmd,cwd=BASE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

def main():
 lock=(ROOT/'resume.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 status('VERIFYING_AND_RESUMING')
 rows=prepare()
 if '--prepare' in sys.argv: sys.exit()
 for d in (.01,.1):
  for s in (42,43,44):
   for arm in ('Real','Mixed','RealMatched'):
    if not any(r['arm']==arm and r['delta']==d and r['status']=='supported' for r in rows): continue
    if (m.RUNS/m.rid(arm,d,s)/'test_metrics_final.json').exists(): continue
    _,ok=m.run_job('EXT',arm,d,s,gpu())
    if not ok: raise RuntimeError(f'Run failed: {arm}, {d}, {s}; inspect logs before resuming')
    subprocess.run([PY,str(ROOT/'scripts/analyze_extension.py')],check=True)
 for s in (42,43,44):
  for arm in ('Real','Mixed','RealMatched'):
   nonprivate(arm,s,gpu())
   subprocess.run([PY,str(ROOT/'scripts/analyze_extension.py')],check=True)
 status('FINAL_PAIRED_ANALYSIS')
 subprocess.run([PY,str(ROOT/'scripts/analyze_extension.py'),'--bootstrap'],check=True)
 missing=json.loads((ROOT/'MISSING_RUNS.json').read_text());assert not missing,missing
 for r in json.loads((ROOT/'repair_20261117_before/COMPLETED_RUN_HASHES.json').read_text()):
  with open(r['path'],'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256'],r['path']
 status('COMPLETE',DP_extension_complete=18,nonprivate_complete=9,accepted_DP_artifacts_unchanged=True)

if __name__=='__main__':
 try:main()
 except BaseException as e:
  status('FAILED',error=str(e),traceback=traceback.format_exc());raise
