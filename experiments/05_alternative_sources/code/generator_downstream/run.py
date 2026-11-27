# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: ed38829305177149d3b80a065471b1619713a1af4ebec100ad06c86908b28457
"""Restartable benchmark: verify reuse, train only missing fits, lock, evaluate, report."""
import os,sys,json,subprocess,traceback,fcntl,time
from pathlib import Path
from prepare import ROOT,WS,OLD,DATA,sha,save,write
PY='$MDP_PYTHON'
def status(stage,**kw):
 save(ROOT/'STATUS.json',dict(stage=stage,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw));print(stage,kw,flush=True)
def verify(j):
 d=Path(j['output']);t=json.loads((d/'training_results.json').read_text());a=t['rc_args'];dp=t['rc_dp_setup']
 expected=dict(model='swin_t',head_type='ref_mlp',freeze_backbone=True,normalize_05=True,simple_augmentation=True,richard_finetuning=True,select_by_auprc=True,validation_positive_class='benign',dp_require_epsilon_near_target_for_selection=True,epochs=300,delta=.0001,batch_size=128,max_grad_norm=1,optimizer='adamw',weight_decay=1e-8,label_smoothing=.1,dp_accountant='rdp',epsilon=1,learning_rate=.001,seed=j['seed'],image_size=224,resize_mode='squash',enable_dp=True,no_early_stopping=True)
 for k,v in expected.items():assert a[k]==v,(j['arm'],j['seed'],k,a.get(k),v)
 assert not a.get('pretrained_checkpoint') and not a.get('use_weighted_sampler') and a.get('divisor_override') is None
 assert Path(a['val_data_path']).resolve()==(DATA/'cbis-ddsm/val').resolve()
 assert len(t['epochs'])==300
 n=1104 if j['arm']=='Real' else 4104;steps=9 if j['arm']=='Real' else 33
 assert dp['n_train']==n and dp['steps_per_epoch']==steps and abs(dp['sample_rate']-1/steps)<1e-15
 assert dp['max_grad_norm']==1
 eligible=[i for i,e in enumerate(t['epsilon']) if .75<=e<=1.05]
 ep=max(eligible,key=lambda i:(t['val_auprc'][i],-t['val_loss'][i]))
 assert ep==t['rc_selections']['auprc_gate']['epoch_index0']
 from opacus.accountants import RDPAccountant
 ac=RDPAccountant();ac.history=[(dp['noise_multiplier'],dp['sample_rate'],steps*300)]
 assert abs(ac.get_epsilon(delta=.0001)-t['epsilon'][-1])<1e-8
 import torch
 ck=torch.load(d/'best_model.pth',map_location='cpu',weights_only=False)
 assert ck['epoch']==ep and not ck.get('fallback_final_checkpoint')
 assert ck['head_learning_rate']==.001 and ck['class_to_idx']=={'is_benign_false':0,'is_benign_true':1}
 assert tuple(ck['model_state_dict']['head.0.weight'].shape)==(384,768)
 assert tuple(ck['model_state_dict']['head.2.weight'].shape)==(2,384)
 return dict(arm=j['arm'],seed=j['seed'],training_sha256=sha(d/'training_results.json'),checkpoint_sha256=sha(d/'best_model.pth'),selected_epoch_index0=ep,selected_epsilon=t['epsilon'][ep],q=dp['sample_rate'],noise_multiplier=dp['noise_multiplier'],updates=steps*300,preprocessing='RGB, bilinear squash224; flips train; normalize0.5',verified=True)
def command(j):
 flags='--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 --weight_decay 0.00000001 --optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping --richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32 --learning_rate 0.001 --batch_size 128 --enable_dp --delta 0.0001 --dp_accountant rdp --dp_require_epsilon_near_target_for_selection --max_grad_norm 1.0'.split()
 return [PY,str(ROOT/'scripts/train_classifier.py'),'--experiment_id',j['id'],'--output_dir',j['output'],*flags,'--data_path',j['data_path'],'--val_data_path',str(DATA/'cbis-ddsm/val'),'--epsilon','1','--lr_override','0.001','--seed',str(j['seed'])]
def call(cmd,log,gpu=None):
 env={**os.environ,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','PYTHONUNBUFFERED':'1'}
 if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
 with Path(log).open('a') as f:
  f.write('\n'+json.dumps(cmd)+'\n');f.flush()
  subprocess.run(cmd,cwd=WS,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
 lock=(ROOT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 frozen=json.loads((ROOT/'SOURCE_FREEZE.json').read_text())
 for p,h in frozen['files'].items():assert sha(ROOT/p)==h,p
 jobs=json.loads((ROOT/'JOBS.json').read_text());verified=[verify(j) for j in jobs if j['reuse']]
 assert len({r['noise_multiplier'] for r in verified if r['arm']!='Real'})==1
 write(ROOT/'checks/REUSE_VERIFICATION.csv',verified)
 # Validate clean generator checkpoint and the source pools on every restart.
 for r in __import__('prepare').read(ROOT/'provenance/POOL_MANIFEST.csv'):assert sha(r['path'])==r['sha256']
 for j in jobs:
  if j['reuse']:continue
  d=Path(j['output']);d.mkdir(exist_ok=True)
  if not (d/'training_results.json').exists():
   status('TRAINING',arm=j['arm'],seed=j['seed'])
   from common import gpu
   i=gpu(min_free=6500)
   save(d/'CONFIG.json',dict(job=j,command=command(j),protocol_sha256=sha(ROOT/'PROTOCOL.json')))
   call(command(j),d/'train.log',i)
  r=verify(j);assert r['noise_multiplier']==next(x['noise_multiplier'] for x in verified if x['arm']=='ccnet')
  verified=[x for x in verified if not(x['arm']==r['arm'] and x['seed']==r['seed'])]+[r]
  write(ROOT/'checks/ALL_RUN_VERIFICATION.csv',verified)
 # All choices locked without opening test predictions for any new model.
 if not (ROOT/'DECISIONS_LOCKED.json').exists():save(ROOT/'DECISIONS_LOCKED.json',dict(protocol_sha256=sha(ROOT/'PROTOCOL.json'),runs=verified,test_selection=False,lr_fixed_by_user=.001))
 for j in jobs:
  if j['reuse']:continue
  d=Path(j['output']);target=Path(j['prediction_dir']);target.mkdir(exist_ok=True)
  if (target/'EVAL_COMPLETE.json').exists():continue
  from common import gpu
  status('EVALUATING',arm=j['arm'],seed=j['seed'])
  cmd=[PY,str(ROOT/'scripts/evaluate_classifier.py'),'--checkpoint',str(d/'best_model.pth'),'--test_data_cbis',str(DATA/'cbis-ddsm/test'),'--test_data_bcdr',str(DATA/'bcdr/test'),'--model','swin_t','--device','cuda','--batch_size','128','--normalize_05','--positive_class','both','--save_predictions','--output_file',str(target/'test_metrics.json')]
  call(cmd,target/'evaluation.log',gpu(min_free=6500))
  save(target/'EVAL_COMPLETE.json',dict(decisions_sha256=sha(ROOT/'DECISIONS_LOCKED.json')))
 status('STATISTICAL_ANALYSIS')
 call([PY,str(ROOT/'analyze.py')],ROOT/'logs/analysis.log')
 status('COMPLETE')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  status('FAILED',error=str(e),traceback=traceback.format_exc());raise
