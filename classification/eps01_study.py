#!/usr/bin/env python3
"""Supervisor addition (2026-11-20): epsilon = 0.1 block for tab:absolute_main.

Adapted from analysis/table1_completion_study_20261114/run_study.py (gated, accepted driver).
Unchanged: trainers (train_swin.py = accepted train_classifier_rc.py + logging-only diff; train_dino.py =
accepted dinov3_train_head_arms.py + logging/test-deferral diff), evaluator, Opacus 1.5.4
make_private_with_epsilon (RDP, Poisson, secure_mode=False), delta 1e-4, C=1, 300 epochs, logical batch 128,
selection = max benign-positive validation AUPRC among epochs whose running epsilon lies in [0.75,1.05]x target
(exact tie -> lower val loss), LR = argmax of mean selected val AUPRC over seeds 42-44 (exact tie -> smaller LR).
Changed: target epsilon 0.1; Mixed (Real+Syn) is included for Swin with realsyn_train (4104, q=1/33, 9900 updates);
gates are epsilon=1 reproductions of accepted Table-2 runs; test evaluation only after the backbone's LR
decisions are locked; ten-seed extension (45-51) for Real/Mixed at the locked LR.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import os, sys, json, time, csv, hashlib, subprocess, threading, traceback, importlib.util, statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from opacus.accountants import RDPAccountant

ROOT = Path(__file__).resolve().parent.parent           # analysis/midl_supervisor_additions_20261120
WS = Path(MDP.WS)
PY = MDP.PYTHON
RUNS = Path(str(MDP.RESULTS) + '/midl_supervisor_additions_20261120')
DATA = Path(MDP.DATA); FOLD = DATA / 'clean_richard_stage1_v1'; VAL = DATA / 'cbis-ddsm/val'
PF = Path(str(MDP.RESULTS) + '/paper_final')
T1 = WS / 'analysis/table1_completion_study_20261114'
FEATURE = Path(str(MDP.LEGACY_RESULTS) + '/MIDL_DINOV3_LAMBDA_v1/features/dinov3_vits16_lvd1689m_cls_features.pt')
SCR = Path(__file__).resolve().parent  # public release: flat scripts dir; EVAL = SCR / 'accepted_evaluator.py'
FREEZE = {
    'train_swin.py': '2341eeec5e43bd59a4791a8d4b4f082f787b2738e4a58b16c70d36d1f4b82d00',
    'train_dino.py': '6f6f39591eecd6d6041fde69b07633b345b7a982d67351255df71b46ac27b940',  # executed version: 9db6acaabc3b162a11be596130e79ee059b96635b831b55ff2d37af5c253065f
    'accepted_evaluator.py': '1b427fcd784799e22fdc1da07a76278218414c5d8f312a20d242e48496eb5df8',
    'accepted_swin.py': '31559ee2e9dcadf9bd31b6465bb5731d757e97a91a7e5f7fbeb0ac43ad5534ff',
    'accepted_dino.py': 'd23356878cc73d46cbb223b118e707e15b5a2c4a3ec71d03e3fe947248042e20',  # executed version: ef96d08febf9612e693a71aaf9d724a521e9f10d6cffa9aceb156ae9a9eb708e
    'features': '91bb1eb8821aecccd5301dec3fd31a248154dc064c90f96aa8758cc954029e34',
}
EPS = 0.1
GRID = {'Real': [1e-5, 1e-4, 1e-3, 1e-2], 'Mixed': [1e-5, 1e-4, 1e-3, 1e-2], 'SynPre': [1e-5, 1e-3]}
SEEDS3 = [42, 43, 44]; EXT = list(range(45, 52))
EXPECTED = {'Real': (1104, 2700), 'SynPre': (1104, 2700), 'Mixed': (4104, 9900)}
GPU_MIN_FREE_MB = 8000
LOCK = threading.Lock(); GPU_LOCK = threading.Lock(); CLAIMED = set(); STATUS = {}


def now(): return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def save(p, x, exclusive=False):
    p = Path(p)
    if exclusive:
        with p.open('x') as f: json.dump(x, f, indent=2, default=str)
    else:
        tmp = p.with_name(p.name + '.tmp'); tmp.write_text(json.dumps(x, indent=2, default=str) + '\n'); os.replace(tmp, p)


def log(s):
    with LOCK:
        line = f'{now()} {s}'; print(line, flush=True)
        with (ROOT / 'logs/eps01_controller.log').open('a') as f: f.write(line + '\n')


def status(j, state, **extra):
    with LOCK:
        STATUS[j['id']] = {'state': state, 'updated': now(), **extra}; save(ROOT / 'EPS01_STATUS.json', STATUS)


def stopped(): return (ROOT / 'STOP').exists()


# ----------------------------------------------------------------------------------------------- jobs
SYNNP_INIT = {  # same-seed, same-LR non-private synthetic heads used by the accepted SynPre+RealFT runs (table1 JOBS)
    ('swin', 1e-5): str(MDP.PRIVATE) + '/MIDL_REVIEWER_CONTROLS_20261109/runs/SYNONLY_NP_seed{s}/best_model.pth',
    ('swin', 1e-3): str(MDP.RESULTS) + '/paper_final/lr_tuning_extension/swin_runs/SynOnlyNP_epsnone_lr1e-3_seed{s}/best_model.pth',
    ('dino', 1e-5): str(MDP.RESULTS) + '/paper_final/task5_dinov3_missing_arms/runs/DINOV3_SYNONLY_NP_seed{s}/best_head.pth',
    ('dino', 1e-3): str(T1) + '/runs/dino_SynNP_epsnone_lr0.001_seed{s}/best_head.pth',
}


def rid(bb, route, eps, lr, s): return f'{bb}_{route}_eps{eps:g}_lr{lr:g}_seed{s}'


def job(bb, route, lr, s, stage, eps=EPS, out_root=None, **kw):
    n, steps = EXPECTED[route]
    j = {'id': rid(bb, route, eps, lr, s), 'backbone': bb, 'route': route, 'epsilon': eps, 'lr': lr, 'seed': s, 'stage': stage,
         'delta': 1e-4, 'epochs': 300, 'batch_size': 128, 'expected_n': n, 'expected_updates': steps,
         'output': str((out_root or RUNS / 'eps01_runs') / rid(bb, route, eps, lr, s)), **kw}
    if route == 'SynPre':
        j['init_checkpoint'] = SYNNP_INIT[(bb, lr)].format(s=s)
    return j


def plan():
    gates = [
        {**job('swin', 'Real', 1e-3, 42, 'gate', eps=1, out_root=RUNS / 'eps01_gates'),
         'reference': str(PF / 'eps1_followup/swin_runs/Real_eps1_lr1e-3_seed42')},
        {**job('dino', 'Real', 1e-3, 42, 'gate', eps=1, out_root=RUNS / 'eps01_gates'),
         'reference': str(PF / 'eps1_followup/dinov3_runs/DINOV3_real_eps1_lr1e-3_seed42')},
        {**job('dino', 'Mixed', 1e-3, 42, 'gate', eps=1, out_root=RUNS / 'eps01_gates'),
         'reference': str(PF / 'eps1_followup/dinov3_runs/DINOV3_realsyn_eps1_lr1e-3_seed42')},
    ]
    grid = [job(bb, route, lr, s, 'grid') for bb in ['swin', 'dino'] for route in ['Real', 'SynPre', 'Mixed']
            for lr in GRID[route] for s in SEEDS3]
    return {'created': now(), 'target_epsilon': EPS, 'delta': 1e-4, 'grids': GRID, 'gates': gates, 'grid': grid,
            'extension_rule': 'Real and Mixed, seeds 45-51, at the locked validation-selected LR of each backbone/route; '
                              'created only after that backbone\'s decisions are locked; SynPre stays at seeds 42-44',
            'n_grid': len(grid), 'n_gates': len(gates), 'n_extension_planned': 2 * 2 * len(EXT)}


# ----------------------------------------------------------------------------------------------- execution
def gpu_claim():
    while True:
        if stopped(): raise RuntimeError('STOP requested')
        with GPU_LOCK:
            r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, check=True)
            avail = sorted(((int(l.split(',')[1]), int(l.split(',')[0])) for l in r.stdout.splitlines() if l.strip()), reverse=True)
            for free, i in avail:
                if free >= GPU_MIN_FREE_MB and i not in CLAIMED:
                    CLAIMED.add(i); return i
        log(f'Swin lane waiting for >= {GPU_MIN_FREE_MB} MB free on an unclaimed GPU'); time.sleep(120)


def gpu_release(i):
    with GPU_LOCK: CLAIMED.discard(i)


def command(j, gpu=None):
    out = Path(j['output'])
    if j['backbone'] == 'dino':
        cmd = [PY, str(SCR / 'train_dino.py'), '--features', str(FEATURE), '--arm', {'Real': 'real', 'SynPre': 'real', 'Mixed': 'realsyn'}[j['route']],
               '--epsilon', f"{j['epsilon']:g}", '--seed', str(j['seed']), '--out_dir', str(out), '--epochs', '300', '--batch_size', '128',
               '--lr', f"{j['lr']:g}", '--threads', '4', '--expect_n', str(j['expected_n'])]
        if j.get('init_checkpoint'): cmd += ['--init_head', j['init_checkpoint']]
        return cmd, {**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': ''}
    common = ('--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 --weight_decay 0.00000001 '
              '--optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping '
              '--richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32').split()
    data = FOLD / ('realsyn_train' if j['route'] == 'Mixed' else 'real_train')
    cmd = [PY, str(SCR / 'train_swin.py'), '--experiment_id', j['id'], '--output_dir', str(out), '--seed', str(j['seed']), *common,
           '--learning_rate', '0.00001', '--data_path', str(data), '--val_data_path', str(VAL), '--batch_size', '128', '--enable_dp',
           '--delta', '0.0001', '--max_grad_norm', '1.0', '--dp_accountant', 'rdp', '--dp_require_epsilon_near_target_for_selection',
           '--epsilon', f"{j['epsilon']:g}"]
    # accepted launchers pass --lr_override for every LR except the trainer's forced 1e-5
    if j['lr'] != 1e-5: cmd += ['--lr_override', {1e-4: '0.0001', 1e-3: '0.001', 1e-2: '0.01'}[j['lr']]]
    if j.get('init_checkpoint'): cmd += ['--pretrained_checkpoint', j['init_checkpoint'], '--finetune_head_strategy', 'keep']
    return cmd, {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
                 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}


def metadata(j):
    d = Path(j['output'])
    if j['backbone'] == 'dino':
        m = json.load((d / 'training_metadata.json').open())
        return {'epoch': m['selected_epoch_0based'], 'val': m['val_auprc_benign_selected'], 'eps_selected': m.get('epsilon_selected'),
                'eps_full': m.get('epsilon_full_run'), 'sigma': m.get('sigma'), 'q': m.get('sample_rate'),
                'steps': m.get('actual_accountant_optimizer_updates'), 'history': m['accountant_history'], 'raw': m}
    t = json.load((d / 'training_results.json').open()); sel = t['rc_selections']['auprc_gate']; ep = sel['epoch_index0']
    setup = t.get('rc_dp_setup') or {}
    return {'epoch': ep, 'val': t['val_auprc'][ep], 'eps_selected': t['epsilon'][ep], 'eps_full': t['epsilon'][-1],
            'sigma': setup.get('noise_multiplier'), 'q': setup.get('sample_rate'), 'steps': t['actual_optimizer_updates'][-1],
            'history': t['actual_accountant_history'][-1], 'raw': t}


def finish_training(j):
    d = Path(j['output']); m = metadata(j)
    if j['backbone'] == 'swin':
        c = torch.load(d / 'best_model.pth', map_location='cpu', weights_only=False); assert not c.get('fallback_final_checkpoint')
        assert c['validation_samples'] == 192 and c['train_samples'] == j['expected_n'], (c['validation_samples'], c['train_samples'])
        t = m['raw']; assert t['rc_args']['freeze_backbone'] and t['rc_args']['unfreeze_last_n'] == 1
        assert abs(t['rc_args']['epsilon'] - j['epsilon']) < 1e-12
        h = torch.load(d / 'rc_head_final.pt', map_location='cpu', weights_only=False)
        for k, v in h['head_state_dict'].items(): c['model_state_dict'][k] = v
        c['epoch'] = h['epoch']; c['epsilon'] = h.get('epsilon'); c['study_checkpoint_rule'] = 'final_epoch'
        torch.save(c, d / 'final_model.pth'); del c, h
    else:
        r = m['raw']; assert r['N_train'] == j['expected_n'] and r['backbone_meta']['n_trainable_backbone_params'] == 0
        assert abs(r['target_epsilon'] - j['epsilon']) < 1e-12
        assert len(json.load((d / 'training_trace.json').open())) == 300
    assert len(list((d / 'validation_epochs').glob('epoch_*.json'))) == 300
    ck = d / ('best_head.pth' if j['backbone'] == 'dino' else 'best_model.pth')
    ac = RDPAccountant(); ac.history = [tuple(x) for x in m['history']]; ef = ac.get_epsilon(delta=1e-4)
    # epsilon of the selected checkpoint, recomputed from (sigma, q, steps-at-selection)
    steps_per_epoch = j['expected_updates'] // 300
    ac2 = RDPAccountant(); ac2.history = [(m['sigma'], m['q'], steps_per_epoch * (m['epoch'] + 1))]; es = ac2.get_epsilon(delta=1e-4)
    check = {'run_id': j['id'], 'selected_epoch_0based': m['epoch'], 'selected_validation_benign_auprc': m['val'],
             'checkpoint_sha256': sha(ck), 'head_only': True, 'validation_samples': 192, 'actual_optimizer_updates': m['steps'],
             'expected_optimizer_updates': j['expected_updates'], 'accountant_history': m['history'], 'sigma': m['sigma'], 'q': m['q'],
             'epsilon_full_logged': m['eps_full'], 'epsilon_full_recomputed': ef, 'epsilon_selected_logged': m['eps_selected'],
             'epsilon_selected_recomputed': es, 'target_epsilon': j['epsilon'], 'delta': 1e-4,
             'selection_window': [0.75 * j['epsilon'], 1.05 * j['epsilon']]}
    ok = (m['steps'] == j['expected_updates'] and abs(ef - m['eps_full']) < 1e-9 and ef <= j['epsilon'] + 1e-8
          and abs(es - m['eps_selected']) < 1e-9 and 0.75 * j['epsilon'] <= m['eps_selected'] <= 1.05 * j['epsilon'])
    check['ALL_ACCOUNTING_CHECKS_PASS'] = ok
    save(d / 'ACCOUNTING_AND_CONFIG_CHECK.json', check, exclusive=True)
    if not ok: raise RuntimeError(f'accounting check failed for {j["id"]}: {check}')
    save(d / 'TRAIN_COMPLETE.json', {'time': now(), 'metadata': {k: v for k, v in m.items() if k not in ('raw', 'history')},
                                     'test_evaluation': 'DEFERRED'}, exclusive=True)


def train(j):
    d = Path(j['output'])
    if (d / 'TRAIN_COMPLETE.json').exists(): status(j, 'TRAIN_COMPLETE_REUSED_LOCAL'); return True
    if d.exists(): raise RuntimeError(f'Partial output exists; never overwritten: {d}')
    if j.get('init_checkpoint'): assert Path(j['init_checkpoint']).is_file(), j['init_checkpoint']
    gpu = gpu_claim() if j['backbone'] == 'swin' else None
    try:
        cmd, env = command(j, gpu); d.mkdir(parents=True)
        cfg = {**j, 'command': cmd, 'environment': {k: env.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTORCH_CUDA_ALLOC_CONF']},
               'trainer_sha256': sha(cmd[1]), 'started': now()}
        if j.get('init_checkpoint'): cfg['stage1_checkpoint_sha256'] = sha(j['init_checkpoint'])
        save(d / 'CONFIG.json', cfg, exclusive=True); status(j, 'TRAINING', gpu=gpu, output=str(d)); log(f'START {j["id"]} gpu={gpu}')
        with (d / 'train.log').open('x') as f: r = subprocess.run(cmd, cwd=WS, env=env, stdout=f, stderr=subprocess.STDOUT)
    finally:
        if gpu is not None: gpu_release(gpu)
    if r.returncode: raise RuntimeError(f'training exit {r.returncode}; see {d}/train.log')
    finish_training(j); status(j, 'TRAIN_COMPLETE', output=str(d)); log('TRAIN_COMPLETE ' + j['id']); return True


def safe_train(j):
    if stopped(): status(j, 'NOT_STARTED_STOP'); return False
    try: return train(j)
    except Exception as e:
        d = Path(j['output'])
        save((d / 'FAILURE.json') if d.is_dir() else ROOT / 'checks' / f'{j["id"]}_FAILURE.json',
             {'error': str(e), 'traceback': traceback.format_exc(), 'time': now()})
        status(j, 'FAILED', error=str(e)); log('FAILED ' + j['id'] + ' ' + str(e)); return False


def get_predictions(d, bb, final=False):
    out = {}; d = Path(d)
    if bb == 'dino':
        p = d / ('final_test_predictions.csv' if final else 'test_predictions.csv')
        for r in csv.DictReader(p.open()): out[(r['dataset'], r['relative_path'])] = (int(r['gt_malignant']), float(r['p_malignant']))
    else:
        if final: d = d / 'final_epoch'
        for ds in ['cbis_ddsm', 'bcdr']:
            for r in csv.DictReader((d / f'predictions_{ds}_test_metrics.csv').open()):
                out[(ds, r['class_name'] + '/' + r['filename'])] = (int(r['malignant_label']), float(r['malignant_probability']))
    return out


def evaluate_dino(j):
    d = Path(j['output']); blob = torch.load(FEATURE, map_location='cpu', weights_only=False)
    spec = importlib.util.spec_from_file_location('eps01_dino_eval', SCR / 'train_dino.py'); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); torch.set_num_threads(4)
    for final in [False, True]:
        ck = torch.load(d / ('final_head.pth' if final else 'best_head.pth'), map_location='cpu', weights_only=False)
        head = mod.make_head(384); head.load_state_dict(ck['head_state_dict']); metrics = {}; rows = []
        for ds in ['cbis_test', 'bcdr_test']:
            s = blob['sets'][ds]; p = mod.predict(head, s['features']).numpy(); y = (s['targets'].numpy() == 0).astype(int)
            metrics[ds] = {'n': len(y), 'n_malignant': int(y.sum()), 'auroc': float(roc_auc_score(y, p[:, 0])),
                           'auprc_malignant': float(average_precision_score(y, p[:, 0])), 'positive_class': 'malignant'}
            rows += [{'dataset': ds, 'relative_path': rp, 'gt_malignant': int(t), 'p_malignant': float(a[0]), 'p_benign': float(a[1])}
                     for rp, t, a in zip(s['relative_paths'], y, p)]
        f = d / ('final_test_predictions.csv' if final else 'test_predictions.csv')
        with f.open('x', newline='') as h: w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        save(d / ('final_test_metrics.json' if final else 'test_metrics.json'),
             {'test': metrics, 'checkpoint_epoch_0based': ck['epoch'], 'positive_class': 'malignant'}, exclusive=True)


def evaluate_swin(j):
    d = Path(j['output']); i = gpu_claim()
    try:
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(i), 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
        for final in [False, True]:
            target = d / 'final_epoch' if final else d; target.mkdir(exist_ok=True)
            ck = d / ('final_model.pth' if final else 'best_model.pth')
            cmd = [PY, str(EVAL), '--checkpoint', str(ck), '--test_data_cbis', str(DATA / 'cbis-ddsm/test'), '--test_data_bcdr', str(DATA / 'bcdr/test'),
                   '--model', 'swin_t', '--device', 'cuda', '--batch_size', '128', '--normalize_05', '--positive_class', 'both',
                   '--save_predictions', '--output_file', str(target / 'test_metrics.json')]
            with (target / 'evaluation.log').open('x') as f: r = subprocess.run(cmd, cwd=WS, env=env, stdout=f, stderr=subprocess.STDOUT)
            assert r.returncode == 0, (cmd, r.returncode)
    finally:
        gpu_release(i)


def evaluate(j, lock_file):
    d = Path(j['output'])
    if (d / 'EVAL_COMPLETE.json').exists(): return True
    if not (d / 'TRAIN_COMPLETE.json').exists(): return False
    assert Path(lock_file).exists(), 'decision lock missing; test evaluation refused'
    try:
        log('EVALUATE ' + j['id']); (evaluate_dino if j['backbone'] == 'dino' else evaluate_swin)(j)
        save(d / 'EVAL_COMPLETE.json', {'time': now(), 'decision_lock': str(lock_file), 'decision_lock_sha256': sha(lock_file)}, exclusive=True)
        status(j, 'EVALUATED'); return True
    except Exception as e:
        save(d / 'EVALUATION_FAILURE.json', {'error': str(e), 'traceback': traceback.format_exc(), 'time': now()})
        status(j, 'EVALUATION_FAILED', error=str(e)); log('EVALUATION_FAILED ' + j['id'] + ' ' + str(e)); return False


def ref_epoch_and_eps(ref, bb):
    ref = Path(ref)
    if bb == 'dino':
        tr = json.load((ref / 'training_trace.json').open()); m = json.load((ref / 'test_metrics.json').open())
        return m['selected_epoch_0based'], [r['epsilon'] for r in tr]
    t = json.load((ref / 'training_results.json').open())
    return t['rc_selections']['auprc_gate']['epoch_index0'], t['epsilon']


def gate(j):
    try:
        train(j); d = Path(j['output']); m = metadata(j)
        lockf = d / 'GATE_FIXED_DECISION.json'
        if not lockf.exists():
            save(lockf, {'purpose': 'reproduction of accepted epsilon=1 Table-2 run; not a scientific replicate', 'lr': j['lr'],
                         'seed': j['seed'], 'epsilon': j['epsilon'], 'created': now()}, exclusive=True)
        evaluate(j, lockf)
        a = get_predictions(d, j['backbone']); b = get_predictions(j['reference'], j['backbone']); assert a.keys() == b.keys()
        diff = max(abs(a[k][1] - b[k][1]) for k in a); labels_equal = all(a[k][0] == b[k][0] for k in a)
        new_eps = [r['epsilon'] for r in json.load((d / 'training_trace.json').open())] if j['backbone'] == 'dino' else m['raw']['epsilon']
        old_ep, old_eps = ref_epoch_and_eps(j['reference'], j['backbone'])
        tol = 0.0 if j['backbone'] == 'swin' else 1e-6   # DINO CPU float nondeterminism (|dp| 1.8e-7 seen 2026-11-11), predeclared
        ok = diff <= tol and labels_equal and new_eps == old_eps and m['epoch'] == old_ep
        res = {'gate': j['id'], 'reference': j['reference'], 'max_abs_prediction_difference': diff, 'tolerance': tol,
               'bit_identical': diff == 0.0, 'labels_equal': labels_equal, 'privacy_history_identical': new_eps == old_eps,
               'selected_epoch_new_old': [m['epoch'], old_ep], 'PASS': ok, 'created': now()}
        save(ROOT / 'checks' / f'GATE_{j["id"]}.json', res); log('GATE ' + json.dumps(res)); status(j, 'GATE_PASS' if ok else 'GATE_FAILED')
        return ok
    except Exception as e:
        save(ROOT / 'checks' / f'GATE_{j["id"]}_FAILURE.json', {'error': str(e), 'traceback': traceback.format_exc(), 'time': now()})
        status(j, 'GATE_FAILED', error=str(e)); log('GATE FAILED ' + j['id'] + ' ' + str(e)); return False


def decide(bb, grid):
    locked = []
    for route in ['Real', 'Mixed', 'SynPre']:
        per, missing = {}, []
        for j in [x for x in grid if x['backbone'] == bb and x['route'] == route]:
            if not (Path(j['output']) / 'TRAIN_COMPLETE.json').exists(): missing.append(j['id']); continue
            m = metadata(j)
            per.setdefault(f"{j['lr']:g}", {})[j['seed']] = {'id': j['id'], 'validation_benign_auprc': m['val'],
                                                            'selected_epoch_0based': m['epoch'], 'epsilon_selected': m['eps_selected']}
        complete_lrs = [lr for lr in GRID[route] if f'{lr:g}' in per and set(per[f'{lr:g}']) == set(SEEDS3)]
        means = {f'{lr:g}': statistics.mean(x['validation_benign_auprc'] for x in per[f'{lr:g}'].values()) for lr in complete_lrs}
        complete = len(complete_lrs) == len(GRID[route])
        best = None
        if complete:
            best = max(GRID[route], key=lambda lr: (means[f'{lr:g}'], -lr))  # exact tie -> smaller LR
        dec = {'backbone': bb, 'route': route, 'epsilon': EPS, 'candidate_grid': GRID[route], 'per_seed': per, 'validation_means': means,
               'selected_lr': best, 'selected_lr_is_grid_edge': best in (min(GRID[route]), max(GRID[route])) if best else None,
               'complete': complete, 'missing_or_failed': missing,
               'criterion': 'mean selected-checkpoint benign-positive validation AUPRC across seeds 42-44; exact tie -> smaller LR',
               'test_results_used': False, 'created': now()}
        p = ROOT / 'decisions' / f'{bb}_{route}_eps0.1.json'; save(p, dec, exclusive=True)
        locked.append({'path': str(p), 'sha256': sha(p), 'complete': complete, 'selected_lr': best})
    lockf = ROOT / 'decisions' / f'{bb}_ALL_DECISIONS_LOCKED.json'
    save(lockf, {'created': now(), 'decisions': locked, 'test_results_used': False, 'test_evaluation_started_for_backbone': False}, exclusive=True)
    log(f'{bb}: validation LR decisions locked: ' + json.dumps(locked)); return lockf, {d_['path'].split('_')[-2]: d_['selected_lr'] for d_ in locked}


def branch(bb, P):
    gates = [g for g in P['gates'] if g['backbone'] == bb]
    for g in gates:
        if not gate(g):
            for j in P['grid']:
                if j['backbone'] == bb: status(j, 'BLOCKED_BY_REPRODUCTION_GATE')
            return
    grid = [j for j in P['grid'] if j['backbone'] == bb]
    order = {'Real': 0, 'SynPre': 1, 'Mixed': 2}; grid.sort(key=lambda j: (order[j['route']], j['lr'], j['seed']))
    workers = 2
    with ThreadPoolExecutor(max_workers=workers) as pool: list(pool.map(safe_train, grid))
    if stopped(): log(f'{bb}: STOP present; not locking decisions'); return
    lockf, _ = decide(bb, grid)
    sel = {}
    for route in ['Real', 'Mixed', 'SynPre']:
        sel[route] = json.load((ROOT / 'decisions' / f'{bb}_{route}_eps0.1.json').open())['selected_lr']
    ext = [job(bb, route, sel[route], s, 'extension') for route in ['Real', 'Mixed'] if sel[route] is not None for s in EXT]
    save(ROOT / 'decisions' / f'{bb}_EXTENSION_JOBS.json', {'created': now(), 'jobs': ext}, exclusive=True)
    # evaluate grid (all LRs; decision already locked) and train+evaluate extension
    with ThreadPoolExecutor(max_workers=workers) as pool: list(pool.map(lambda j: evaluate(j, lockf), grid))
    ext.sort(key=lambda j: (order[j['route']], j['seed']))
    with ThreadPoolExecutor(max_workers=workers) as pool: list(pool.map(lambda j: safe_train(j) and evaluate(j, lockf), ext))
    save(ROOT / 'checks' / f'{bb}_BRANCH_FINISHED.json', {'time': now()}, exclusive=True); log(f'{bb}: branch finished')


def preflight():
    for name, h in FREEZE.items():
        p = FEATURE if name == 'features' else SCR / name
        assert sha(p) == h, (name, sha(p))
    for name, path, want in [('real', FOLD / 'real_train', 1104), ('realsyn', FOLD / 'realsyn_train', 4104), ('validation', VAL, 192),
                             ('cbis_test', DATA / 'cbis-ddsm/test', 402), ('bcdr_test', DATA / 'bcdr/test', 1106)]:
        n = sum(1 for p in path.glob('*/*') if p.suffix.lower() in ['.png', '.jpg', '.jpeg'])
        assert n == want, (name, n, want)
    for (bb, lr), pat in SYNNP_INIT.items():
        for s in SEEDS3: assert Path(pat.format(s=s)).is_file(), pat.format(s=s)
    env = subprocess.run([PY, '-c', 'import torch,opacus,sys; print(sys.version); print(torch.__version__, opacus.__version__)'], capture_output=True, text=True)
    save(ROOT / 'checks' / 'EPS01_PREFLIGHT.json', {'time': now(), 'hashes': FREEZE, 'versions': env.stdout, 'ok': env.returncode == 0})
    log('preflight passed')


def main():
    P = plan(); jp = ROOT / 'EPS01_JOBS.json'
    if jp.exists():
        old = json.load(jp.open()); assert [j['id'] for j in old['grid']] == [j['id'] for j in P['grid']]; P = old
    else:
        save(jp, P, exclusive=True)
    preflight()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fs = [pool.submit(branch, bb, P) for bb in ['dino', 'swin']]
        for f in fs: f.result()
    save(ROOT / 'EPS01_EXECUTION_FINISHED.json', {'time': now(), 'status': STATUS})
    log('ALL DONE')


if __name__ == '__main__':
    try: main()
    except BaseException as e:
        save(ROOT / 'logs' / f'CONTROLLER_FAILURE_{int(time.time())}.json', {'error': str(e), 'traceback': traceback.format_exc(), 'time': now()}); raise
