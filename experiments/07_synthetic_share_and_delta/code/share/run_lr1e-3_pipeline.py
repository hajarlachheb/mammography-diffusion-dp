# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 0c3a56b6f7213e1a7b3251be1865ff99e5a65d8a5ff9527315aba2b1dc49ba73
"""Fixed-protocol tuned lambda sweep; training precedes all test evaluations."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parent
PY = '$MDP_PYTHON'
DATA = Path('$MDP_DATA')

def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str) + '\n')
    tmp.replace(path)

def status(stage, **kw):
    save(ROOT/'STATUS.json', dict(stage=stage, time=time.strftime('%FT%T%z'), **kw))
    print(stage, kw, flush=True)

def run(cmd, log):
    with Path(log).open('a') as f:
        f.write('\nCOMMAND ' + json.dumps(cmd) + '\n'); f.flush()
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)

def main():
    lock = (ROOT/'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    freeze=json.loads((ROOT/'SOURCE_FREEZE.json').read_text())
    for name, digest in freeze.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    jobs=json.loads((ROOT/'JOBS.json').read_text())
    for j in jobs:
        out=ROOT/'runs'/j['id']; out.mkdir(exist_ok=True)
        if (out/'TRAIN_VERIFIED.json').exists(): continue
        assert not (out/'train.log').exists(), 'Partial attempt retained; investigate before rerunning'
        status('TRAINING', job=j['id'])
        flags='--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 --learning_rate 0.00001 --lr_override 0.001 --weight_decay 0.00000001 --optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping --richard_finetuning --device cuda --num_workers 2 --enable_dp --epsilon 6 --delta 0.0001 --max_grad_norm 1.0 --dp_accountant rdp --max_physical_batch_size 32 --dp_require_epsilon_near_target_for_selection'.split()
        cmd=[PY,str(ROOT/'scripts/train.py'),'--experiment_id',j['id'],'--output_dir',str(out),'--data_path',j['data'],'--val_data_path',str(DATA/'cbis-ddsm/val'),'--batch_size',str(j['batch']),'--seed',str(j['seed']),*flags]
        save(out/'CONFIG.json',dict(**j,command=cmd))
        run(cmd,out/'train.log')
        t=json.loads((out/'training_results.json').read_text()); a=t['rc_args']; dp=t['rc_dp_setup']
        assert len(t['epochs'])==300 and a['learning_rate']==.001
        assert dp['n_train']==j['n'] and dp['steps_per_epoch']==j['steps_per_epoch']
        assert abs(dp['sample_rate']-1/j['steps_per_epoch'])<1e-14
        assert t['epsilon'][-1]<=6+1e-7
        import torch
        ck=torch.load(out/'best_model.pth',map_location='cpu',weights_only=False)
        eligible=[i for i,e in enumerate(t['epsilon']) if 4.5<=e<=6.3]
        ep=max(eligible,key=lambda i:(t['val_auprc'][i],-t['val_loss'][i]))
        assert ck['epoch']==ep and ck['head_learning_rate']==.001
        save(out/'TRAIN_VERIFIED.json',dict(selected_epoch_0based=ep,selected_validation_benign_auprc=t['val_auprc'][ep],final_epsilon=t['epsilon'][-1],dp_setup=dp))
    if not (ROOT/'TRAINING_LOCKED.json').exists():
        save(ROOT/'TRAINING_LOCKED.json',dict(time=time.strftime('%FT%T%z'),all_runs=len(jobs),fixed_lr=.001,test_results_used=False))
    rows=[]
    for j in jobs:
        out=ROOT/'runs'/j['id']; status('EVALUATING',job=j['id'])
        if not (out/'EVAL_COMPLETE.json').exists():
            cmd=[PY,str(ROOT/'scripts/evaluate.py'),'--checkpoint',str(out/'best_model.pth'),'--test_data_cbis',str(DATA/'cbis-ddsm/test'),'--test_data_bcdr',str(DATA/'bcdr/test'),'--output_file',str(out/'test_metrics.json'),'--model','swin_t','--device','cuda','--batch_size','64','--normalize_05','--positive_class','both','--save_predictions']
            run(cmd,out/'eval.log'); save(out/'EVAL_COMPLETE.json',dict(time=time.strftime('%FT%T%z')))
        t=json.loads((out/'test_metrics.json').read_text()); row=dict(**j)
        for ds in ['cbis_ddsm','bcdr']:
            for m in ['auc_roc','auc_prc']: row[ds+'_'+m]=t['datasets'][ds]['malignant'][m]
        rows.append(row)
    summary=[]
    for name in dict.fromkeys(j['id'].rsplit('_seed',1)[0] for j in jobs):
        rr=[x for x in rows if x['id'].rsplit('_seed',1)[0]==name]
        s=dict(condition=name,lambda_share=rr[0]['lambda_share'],n_syn=rr[0]['n_syn'],n_seeds=len(rr),epsilon=6,lr=.001)
        for ds in ['cbis_ddsm','bcdr']:
            for m in ['auc_roc','auc_prc']:
                v=[x[ds+'_'+m] for x in rr]; s[ds+'_'+m+'_mean']=statistics.mean(v); s[ds+'_'+m+'_sample_sd']=statistics.stdev(v)
        summary.append(s)
    for name, items in [('PER_RUN.csv',rows),('SUMMARY.csv',summary)]:
        with (ROOT/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0])); w.writeheader(); w.writerows(items)
    status('COMPLETE',summary=str(ROOT/'SUMMARY.csv'))

if __name__=='__main__':
    try: main()
    except BaseException:
        status('FAILED',traceback=traceback.format_exc()); raise
