# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 0cd7a26c12fe4e1881f96382cf4a51229b7ea2dc69adc1f59d039ebb4d0bc3c7
# Embedded verbatim into the accepted trainer by prepare.py. Instrumentation only.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as _clean_common

def _clean_resume_load(out, model, optimizer, privacy_engine):
    path = out / 'resume_state.pt'
    if not path.exists(): return None
    blob = torch.load(path, map_location='cpu', weights_only=False)
    plain = unwrap_model_for_state_dict(model)
    current = plain.state_dict(); current.update(blob['head']); plain.load_state_dict(current)
    optimizer.load_state_dict(blob['optimizer'])
    # Adam state follows parameters back to the selected CUDA device.
    for parameter, values in optimizer.state.items():
        for key, value in values.items():
            if torch.is_tensor(value) and key != 'step': values[key] = value.to(parameter.device)
    privacy_engine.accountant.load_state_dict(blob['accountant'])
    _RC.update(blob['rc'])
    for name, ck in blob['selection_heads'].items(): _clean_common.atomic_torch(out / name, ck)
    if blob['best']:
        meta, head = blob['best']
        state = {k:v.detach().cpu().clone() for k,v in plain.state_dict().items()}
        state.update(head)
        _clean_common.atomic_torch(out / 'best_model.pth', {**meta, 'model_state_dict':state})
    # Remove only validation files beyond the committed resume boundary by archiving.
    for path in (out/'validation_epochs').glob('epoch_*.json'):
        if int(path.stem.split('_')[-1]) >= blob['next_epoch']:
            archive=out/'interrupted_validation';archive.mkdir(exist_ok=True)
            path.rename(archive/(path.name+'.'+str(__import__('time').time_ns())))
    _clean_common.restore_rng(blob['rng'])
    print('RESUMED accepted classifier at epoch', blob['next_epoch'], flush=True)
    return blob

def _clean_epoch_save(local, rc, args):
    out=Path(args.output_dir); epoch=local['epoch']
    assert all(float(g['lr'])==args.learning_rate for g in local['optimizer'].param_groups)
    history=local['privacy_engine'].accountant.history
    steps=sum(int(x[2]) for x in history)
    assert steps==33*(epoch+1), (epoch,steps)
    assert np.isfinite(local['val_loss']) and np.isfinite(local['val_auprc']) and np.isfinite(local['train_loss'])
    results=local['results']
    results.setdefault('actual_accountant_history',[]).append([list(x) for x in history])
    results.setdefault('actual_optimizer_updates',[]).append(steps)
    results.setdefault('actual_learning_rates',[]).append([float(g['lr']) for g in local['optimizer'].param_groups])
    plain=unwrap_model_for_state_dict(local['model'])
    head={k:v.detach().cpu().clone() for k,v in plain.state_dict().items() if k.startswith('head.')}
    selections={p.name:torch.load(p,map_location='cpu',weights_only=False) for p in out.glob('rc_head_*.pt')}
    best=None
    if (out/'best_model.pth').exists():
        ck=torch.load(out/'best_model.pth',map_location='cpu',weights_only=False)
        best=({k:v for k,v in ck.items() if k!='model_state_dict'}, {k:v for k,v in ck['model_state_dict'].items() if k.startswith('head.')})
    tracking={k:local[k] for k in ['best_val_acc','best_val_auprc','best_val_loss','best_selection_loss','best_early_stopping_auprc','saved_best_checkpoint','patience_counter']}
    rng=_clean_common.rng_state()
    _clean_common.atomic_torch(out/'resume_state.pt',{'next_epoch':epoch+1,'head':head,'optimizer':local['optimizer'].state_dict(),'accountant':local['privacy_engine'].accountant.state_dict(),'rc':rc,'results':results,'tracking':tracking,'rng':rng,'selection_heads':selections,'best':best})
    # No model call, random draw or optimizer mutation occurs in this hook.
    val={'epoch_0based':epoch,'labels_positive':np.asarray(rc['validation_labels']).tolist(),'probability_positive':np.asarray(rc['validation_probs']).tolist()}
    (out/'validation_epochs').mkdir(exist_ok=True)
    _clean_common.save(out/'validation_epochs'/f'epoch_{epoch:03d}.json',val)
    # Existing grad diagnostics can contain NaN in an empty diagnostic bin.
    temp=out/'training_history_progress.json.tmp';temp.write_text(json.dumps(results));os.replace(temp,out/'training_history_progress.json')
