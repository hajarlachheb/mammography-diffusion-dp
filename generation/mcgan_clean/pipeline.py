# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 72d9bca5471d79312d7a591328968ea56473b7ac7218c3581a2803206c127303
"""Persistent, restartable clean generator→pool→36 fits→locked test evaluation."""
import fcntl
import shutil
import statistics
import traceback
from opacus.accountants import RDPAccountant
from common import *

def verify_pool():
    done=json.loads((ROOT/'synthetic/POOL_COMPLETE.json').read_text())
    assert sha(ROOT/'synthetic/POOL_MANIFEST.csv')==done['manifest_sha256']
    rows=readcsv(ROOT/'synthetic/POOL_MANIFEST.csv')
    for r in rows:assert sha(r['path'])==r['sha256']
    real=readcsv(ROOT/'provenance/GENERATOR_ALLOWLIST.csv')
    expected={}
    for r in real:expected[(r['class'],'real__'+Path(r['source_path']).name)]=r['sha256']
    for r in rows:expected[(r['class'],'syn__'+Path(r['path']).name)]=r['sha256']
    actual={(p.parent.name,p.name):sha(p) for p in (ROOT/'mixed').glob('*/*.png')}
    assert actual==expected and len(actual)==4104
    return done

def command(j):
    flags='--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 --weight_decay 0.00000001 --optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping --richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32 --learning_rate 0.00001 --batch_size 128 --enable_dp --delta 0.0001 --dp_accountant rdp --dp_require_epsilon_near_target_for_selection --max_grad_norm 1.0'.split()
    return [PY,str(ROOT/'scripts/train_classifier.py'),'--experiment_id',j['id'],'--output_dir',j['output'],*flags,'--data_path',str(ROOT/'mixed'),'--val_data_path',str(DATA/'cbis-ddsm/val'),'--epsilon',str(j['epsilon']),'--lr_override',str(j['lr']),'--seed',str(j['seed'])]

def finish(j):
    d=Path(j['output']);t=json.loads((d/'training_results.json').read_text());a=t['rc_args'];dp=t['rc_dp_setup']
    assert len(t['epochs'])==300 and t['actual_optimizer_updates'][-1]==9900
    assert len(list((d/'validation_epochs').glob('epoch_*.json')))==300
    assert all(all(lr==j['lr'] for lr in rates) for rates in t['actual_learning_rates'])
    assert a['learning_rate']==j['lr'] and a['delta']==1e-4 and dp['n_train']==4104
    assert dp['steps_per_epoch']==33 and abs(dp['sample_rate']-1/33)<1e-15 and dp['max_grad_norm']==1 and dp['expected_batch_size_used']==124
    ac=RDPAccountant();ac.history=[tuple(x) for x in t['actual_accountant_history'][-1]]
    error=abs(ac.get_epsilon(delta=1e-4)-t['epsilon'][-1]);assert error<1e-9
    assert t['epsilon'][-1]<=j['epsilon']+1e-8
    eligible=[i for i,x in enumerate(t['epsilon']) if .75*j['epsilon']<=x<=1.05*j['epsilon']]
    ep=max(eligible,key=lambda i:(t['val_auprc'][i],-t['val_loss'][i]))
    assert ep==t['rc_selections']['auprc_gate']['epoch_index0']
    ac_selected=RDPAccountant();ac_selected.history=[tuple(x) for x in t['actual_accountant_history'][ep]]
    assert abs(ac_selected.get_epsilon(delta=1e-4)-t['epsilon'][ep])<1e-9
    assert sum(int(x[2]) for x in ac_selected.history)==33*(ep+1)
    validation=json.loads((d/'validation_epochs'/f'epoch_{ep:03d}.json').read_text())
    from sklearn.metrics import average_precision_score
    assert abs(average_precision_score(validation['labels_positive'],validation['probability_positive'])-t['val_auprc'][ep])<1e-12
    best=torch.load(d/'best_model.pth',map_location='cpu',weights_only=False)
    assert not best.get('fallback_final_checkpoint') and best['epoch']==ep
    assert best['train_samples']==4104 and best['validation_samples']==192 and best['head_learning_rate']==j['lr']
    for kind in ['selected','final']:
        head=torch.load(d/('rc_head_auprc_gate.pt' if kind=='selected' else 'rc_head_final.pt'),map_location='cpu',weights_only=False)
        if kind=='selected':assert head['epoch']==ep
        state={k:v.clone() for k,v in best['model_state_dict'].items()};state.update(head['head_state_dict'])
        metadata={k:v for k,v in best.items() if k not in ['model_state_dict','optimizer_state_dict']}
        atomic_torch(d/(kind+'_model.pth'),{**metadata,'epoch':head['epoch'],'epsilon':head['epsilon'],'model_state_dict':state})
    save(d/'TRAIN_COMPLETE.json',{'time':now(),'epochs':300,'updates':9900,'effective_lr':j['lr'],'selected_epoch':ep,'selected_validation':t['val_auprc'][ep],'accounting_error':error,'pool_digest':json.loads((ROOT/'synthetic/POOL_COMPLETE.json').read_text())['pool_digest'],'test_evaluation':'DEFERRED'},exclusive=True)

def main():
    lock=(ROOT/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify_frozen()
    if (ROOT/'FAILURE.json').exists():
        status('BLOCKED_RECORDED_FAILURE',file=str(ROOT/'FAILURE.json'));return
    if not (ROOT/'generator/TRAIN_COMPLETE.json').exists():
        i=gpu();status('STARTING_GENERATOR',gpu=i)
        run([PY,'-u',str(ROOT/'generator_stage.py'),'train'],ROOT/'logs/generator.log',i)
    if not (ROOT/'synthetic/POOL_COMPLETE.json').exists():
        status('GENERATING_FIXED_POOL')
        run([PY,'-u',str(ROOT/'generator_stage.py'),'generate'],ROOT/'logs/generation.log')
    pool=verify_pool();jobs=json.loads((ROOT/'JOBS.json').read_text())
    for j in jobs:
        d=Path(j['output']);d.mkdir(exist_ok=True)
        if (d/'TRAIN_COMPLETE.json').exists():continue
        if not (d/'CONFIG.json').exists():save(d/'CONFIG.json',{**j,'command':command(j),'pool':pool,'protocol_sha256':sha(ROOT/'PROTOCOL.json'),'trainer_sha256':sha(ROOT/'scripts/train_classifier.py')},exclusive=True)
        if not (d/'training_results.json').exists():
            verify_pool();i=gpu();status('CLASSIFIER_TRAINING',job=j['id'],gpu=i)
            run(command(j),d/'train.log',i)
        finish(j)
    decision=ROOT/'decisions/ALL_DECISIONS_LOCKED.json'
    if not decision.exists():
        choices=[]
        for eps in [1,6,60]:
            bylr={}
            for lr in [1e-5,1e-4,1e-3,1e-2]:
                rs=[j for j in jobs if j['epsilon']==eps and j['lr']==lr];assert len(rs)==3
                bylr[lr]=[json.loads((Path(j['output'])/'TRAIN_COMPLETE.json').read_text())['selected_validation'] for j in rs]
            means={lr:statistics.mean(scores) for lr,scores in bylr.items()}
            choices.append({'epsilon':eps,'delta':1e-4,'per_seed_validation':bylr,'validation_means':means,'selected_lr':max(sorted(means),key=means.get),'seeds':[42,43,44],'test_results_used':False})
        save(decision,{'created':now(),'decisions':choices,'all36trained':True,'test_results_used':False,'test_evaluation_started':False},exclusive=True)
        save(ROOT/'decisions/DECISION_HASH.json',{'sha256':sha(decision)},exclusive=True)
    assert sha(decision)==json.loads((ROOT/'decisions/DECISION_HASH.json').read_text())['sha256']
    for j in jobs:
        d=Path(j['output'])
        for kind in ['selected','final']:
            target=d/kind;target.mkdir(exist_ok=True)
            if (target/'EVAL_COMPLETE.json').exists():continue
            # Preserve a partially written evaluation and rerun in a new directory.
            if (target/'test_metrics.json').exists() or list(target.glob('predictions*')):
                target.rename(d/(kind+'_interrupted_'+str(time.time_ns())));target.mkdir()
            i=gpu();status('TEST_EVALUATION',job=j['id'],checkpoint=kind,gpu=i)
            cmd=[PY,str(ROOT/'scripts/evaluate_classifier.py'),'--checkpoint',str(d/(kind+'_model.pth')),'--test_data_cbis',str(DATA/'cbis-ddsm/test'),'--test_data_bcdr',str(DATA/'bcdr/test'),'--model','swin_t','--device','cuda','--batch_size','128','--normalize_05','--positive_class','both','--save_predictions','--output_file',str(target/'test_metrics.json')]
            run(cmd,target/'evaluation.log',i)
            save(target/'EVAL_COMPLETE.json',{'time':now(),'decision_sha256':sha(decision),'decision_precedes_evaluation':True},exclusive=True)
    status('VERIFYING_AND_EXPORTING')
    run([PY,str(ROOT/'export_results.py')],ROOT/'logs/export.log')
    status('COMPLETE',export=str(ROOT/'LATEST_EXPORT.json'))

if __name__=='__main__':
    try:main()
    except BaseException as error:
        save(ROOT/'FAILURE.json',{'time':now(),'error':str(error),'traceback':traceback.format_exc(),'protocol_changed':False})
        status('FAILED',error=str(error))
        # A scientific/numerical failure stops the service; no silent automatic retry.
