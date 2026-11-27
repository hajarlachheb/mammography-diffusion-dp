#!/usr/bin/env python3
"""Reviewer requests Q3 + Q5 (2026-11-26). Usage: q345_driver.py swin|dino

Q3  CC-NET Pretrain (SynPre+RealFT) at eps=1, lr 1e-3, seeds 45-51 (42-44 already accepted in table1_completion_study).
    Stage-1 heads = the existing non-private CC-NET heads of the eps=0.1 SynPre extension (synnp_ext, lr 1e-3, seeds 45-51).
Q5  VinDr Pretrain: stage 1 = non-private head on the 3,000 VinDr-Mammo mass crops (R3a filler pool, BI-RADS proxy labels),
    exactly the CC-NET synthetic-only recipe (same command; only the training images differ); stage 2 = DP fine-tune on the
    1,104 real CBIS-DDSM records at eps 0.1 (seeds 42-51) and eps 1 (seeds 42-44), lr 1e-3 (= the CC-NET Pretrain LR).
No LR search: the LR is fixed a priori to the accepted SynPre LR (written to DECISION_LOCK.json before any test eval).
Pipeline = eps01_study (frozen trainer hashes, accounting checks, evaluator). ROOT/RUNS are redirected to this study,
so nothing in the accepted folders is written. Gate: seed 42 eps=1 CC-NET SynPre is retrained and must reproduce the
accepted table1 run (eps01_study.gate rule: Swin bit-identical predictions, DINO |dp|<=1e-6, same epoch + eps history)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import sys, json, os, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eps01_study as E

BB = sys.argv[1]; assert BB in ('swin', 'dino')
E.ROOT = Path(str(MDP.WS) + '/analysis/reviewer_q345_20261126')
E.RUNS = Path(str(MDP.RESULTS) + '/reviewer_q345_20261126')
SA = Path(str(MDP.RESULTS) + '/midl_supervisor_additions_20261120')
VINDR_IMG = str(MDP.RESULTS) + '/paper_final/eps1_reviewer_controls/data/r3a_filler_patches'
VINDR_FEAT = E.RUNS / 'features' / 'dinov3_vindr_synonly_features.pt'
LR = 1e-3
LOCK = E.ROOT / 'DECISION_LOCK.json'
_ST = {}
def _status(j, state, **extra):
    with E.LOCK:
        _ST[j['id']] = {'state': state, 'updated': E.now(), **extra}; E.save(E.ROOT / f'STATUS_{BB}.json', _ST)
E.status = _status
def log(s): E.log(f'[q345 {BB}] {s}')

for name in ['train_swin.py', 'train_dino.py', 'accepted_evaluator.py', 'features']:
    p = E.FEATURE if name == 'features' else E.SCR / name
    assert E.sha(p) == E.FREEZE[name], (name, E.sha(p))
if not LOCK.exists():
    E.save(LOCK, {'created': E.now(), 'lr': LR, 'rule': 'fixed a priori = accepted CC-NET SynPre LR (1e-3, both backbones, eps 0.1 and 1); '
                  'no LR search, no test-based choice', 'test_results_used': False}, exclusive=True)


_orig_ref = E.ref_epoch_and_eps
def _ref_epoch_and_eps(ref, bb):
    """table1 DINO references store the selected epoch in training_metadata.json (test_metrics.json uses checkpoint_epoch_0based)."""
    if bb == 'dino':
        ref = Path(ref); m = json.load((ref / 'training_metadata.json').open())
        return m['selected_epoch_0based'], [r['epsilon'] for r in json.load((ref / 'training_trace.json').open())]
    return _orig_ref(ref, bb)
E.ref_epoch_and_eps = _ref_epoch_and_eps


def ck_name(): return 'best_head.pth' if BB == 'dino' else 'best_model.pth'


# ------------------------------------------------------------------ stage 1 (VinDr, non-private)
def stage1_cmd(s, out, gpu=None):
    if BB == 'dino':
        cmd = [E.PY, str(E.SCR / 'train_dino.py'), '--features', str(VINDR_FEAT), '--arm', 'synonly', '--epsilon', '6', '--seed', str(s),
               '--out_dir', str(out), '--epochs', '300', '--batch_size', '128', '--lr', '0.001', '--threads', '4', '--expect_n', '3000', '--no_dp']
        return cmd, {**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': ''}
    common = ('--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 --weight_decay 0.00000001 '
              '--optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping '
              '--richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32').split()
    cmd = [E.PY, str(E.SCR / 'train_swin.py'), '--experiment_id', out.name, '--output_dir', str(out), '--seed', str(s), *common,
           '--learning_rate', '0.00001', '--data_path', VINDR_IMG, '--val_data_path', str(E.VAL), '--batch_size', '128', '--lr_override', '0.001']
    return cmd, {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}


def stage1_gate():
    """Command identity vs the accepted CC-NET synthetic-only stage-1 run, except output paths and the training data."""
    if BB == 'swin':
        ref = json.load(open(str(MDP.RESULTS) + '/paper_final/lr_tuning_extension/swin_runs/SynOnlyNP_epsnone_lr1e-3_seed42/job.json'))['cmd']
        new, _ = stage1_cmd(42, Path('/x/y'), 0)
        drop = ('--experiment_id', '--output_dir', '--data_path')
    else:
        ref = json.load(open(E.T1 / 'runs/dino_SynNP_epsnone_lr0.001_seed42/CONFIG.json'))['command']
        new, _ = stage1_cmd(42, Path('/x/y'))
        drop = ('--out_dir', '--features')
    strip = lambda c: [a for i, a in enumerate(c[2:], 2) if c[i - 1] not in drop and a not in drop]
    ok = strip(ref) == strip(new)
    E.save(E.ROOT / 'checks' / f'STAGE1_COMMAND_GATE_{BB}.json', {'PASS': ok, 'ref': strip(ref), 'new': strip(new), 'ignored': drop, 'time': E.now()})
    return ok


def stage1(s):
    out = E.RUNS / 'q5_stage1' / f'{BB}_VinDrNP_lr0.001_seed{s}'; ck = out / ck_name()
    if (out / 'STAGE1_COMPLETE.json').exists(): return ck
    if out.exists(): raise RuntimeError(f'partial stage-1 output, not overwritten: {out}')
    gpu = E.gpu_claim() if BB == 'swin' else None
    try:
        cmd, env = stage1_cmd(s, out, gpu); out.mkdir(parents=True)
        E.save(out / 'CONFIG.json', {'command': cmd, 'trainer_sha256': E.sha(cmd[1]), 'started': E.now(), 'lr': LR, 'seed': s}, exclusive=True)
        log(f'START VinDr stage1 seed {s} gpu={gpu}')
        with (out / 'train.log').open('x') as f: r = subprocess.run(cmd, cwd=E.WS, env=env, stdout=f, stderr=subprocess.STDOUT)
    finally:
        if gpu is not None: E.gpu_release(gpu)
    if r.returncode: raise RuntimeError(f'stage1 exit {r.returncode}: {out}')
    assert ck.exists()
    if BB == 'swin':
        import torch
        c = torch.load(ck, map_location='cpu', weights_only=False); assert c['train_samples'] == 3000 and c['validation_samples'] == 192
        h = torch.load(out / 'rc_head_final.pt', map_location='cpu', weights_only=False)
        for k, v in h['head_state_dict'].items(): c['model_state_dict'][k] = v
        c['epoch'] = h['epoch']; torch.save(c, out / 'final_model.pth'); del c, h
    else:
        m = json.load(open(out / 'training_metadata.json')); assert m['N_train'] == 3000
    E.save(out / 'STAGE1_COMPLETE.json', {'time': E.now(), 'checkpoint_sha256': E.sha(ck)}, exclusive=True)
    return ck


def eval_stage1(ck):
    out = ck.parent
    if (out / 'EVAL_COMPLETE.json').exists(): return
    (E.evaluate_dino if BB == 'dino' else E.evaluate_swin)({'output': str(out), 'backbone': BB, 'id': out.name})
    E.save(out / 'EVAL_COMPLETE.json', {'time': E.now(), 'decision_lock': str(LOCK), 'role': 'VinDr-only non-private reference'}, exclusive=True)


def stage2(s, eps, init, tag, sub):
    j = E.job(BB, 'SynPre', LR, s, sub, eps=eps, out_root=E.RUNS / sub)
    j['id'] = f'{BB}_{tag}_eps{eps:g}_lr0.001_seed{s}'; j['output'] = str(E.RUNS / sub / j['id']); j['init_checkpoint'] = str(init)
    if E.safe_train(j): E.evaluate(j, LOCK)


def q3(s):
    try: stage2(s, 1, SA / 'synnp_ext' / f'{BB}_SynNP_lr0.001_seed{s}' / ck_name(), 'CCNETPre', 'q3')
    except Exception as e: log(f'Q3 FAILED seed {s}: {e}')


def q5(s):
    try:
        ck = stage1(s); eval_stage1(ck)
        stage2(s, 0.1, ck, 'VinDrPre', 'q5')
        if s <= 44: stage2(s, 1, ck, 'VinDrPre', 'q5')
    except Exception as e: log(f'Q5 FAILED seed {s}: {e}')


if __name__ == '__main__':
    # ---- reproduction gate: accepted CC-NET SynPre eps=1 seed 42
    g = E.job(BB, 'SynPre', LR, 42, 'gate', eps=1, out_root=E.RUNS / 'gates')
    g['reference'] = str(E.T1 / 'runs' / f'{BB}_SynPre_eps1_lr0.001_seed42')
    if not E.gate(g): sys.exit('reproduction gate FAILED; nothing else run')
    if not stage1_gate(): sys.exit('stage-1 command gate FAILED')
    if BB == 'dino':
        while not VINDR_FEAT.exists():
            if E.stopped(): sys.exit('STOP')
            time.sleep(30)
    tasks = [(q5, s) for s in range(42, 52)] + [(q3, s) for s in range(45, 52)]
    with ThreadPoolExecutor(max_workers=2 if BB == 'swin' else 4) as pool:
        list(pool.map(lambda t: t[0](t[1]), tasks))
    E.save(E.ROOT / 'checks' / f'{BB}_FINISHED.json', {'time': E.now()})
    log('finished')
