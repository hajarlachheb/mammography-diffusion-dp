#!/usr/bin/env python3
"""SynPre+RealFT seed extension (45-51) at eps=0.1, LR locked by the validation decision (1e-3 for both backbones
expected; read from decisions/<bb>_SynPre_eps0.1.json and asserted). Stage 1 = non-private synthetic-only head
(same command family as the accepted SynNP runs; table1 driver for DINO, lr_tuning_extension SynOnlyNP for Swin),
stage 2 = DP fine-tuning (eps01_study.command, identical to the grid). Synthetic-only heads are also test-evaluated
as a reference (no selection uses test). Usage: synpre_ext.py dino|swin"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import sys, json, os, subprocess, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eps01_study as E

BB = sys.argv[1]; SEEDS = list(range(45, 52))
STAGE1 = E.RUNS / 'synnp_ext'
dec = json.load(open(E.ROOT / 'decisions' / f'{BB}_SynPre_eps0.1.json')); LR = dec['selected_lr']; assert LR is not None
LOCK = E.ROOT / 'decisions' / f'{BB}_ALL_DECISIONS_LOCKED.json'; assert LOCK.exists()
E.STATUS = {}
_ST = {}
def _status(j, state, **extra):   # own status file; never touch the main driver's EPS01_STATUS.json
    _ST[j['id']] = {'state': state, 'updated': E.now(), **extra}; E.save(E.ROOT / f'SYNPRE_EXT_{BB}_STATUS.json', _ST)
E.status = _status


def log(s): E.log(f'[synpre_ext {BB}] {s}')


def stage1_cmd(s, out, gpu=None):
    if BB == 'dino':
        cmd = [E.PY, str(E.SCR / 'train_dino.py'), '--features', str(E.FEATURE), '--arm', 'synonly', '--epsilon', '6', '--seed', str(s),
               '--out_dir', str(out), '--epochs', '300', '--batch_size', '128', '--lr', f'{LR:g}', '--threads', '4', '--expect_n', '3000', '--no_dp']
        env = {**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': ''}
        return cmd, env
    common = ('--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 --weight_decay 0.00000001 '
              '--optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 --select_by_auprc --no_early_stopping '
              '--richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32').split()
    cmd = [E.PY, str(E.SCR / 'train_swin.py'), '--experiment_id', out.name, '--output_dir', str(out), '--seed', str(s), *common,
           '--learning_rate', '0.00001', '--data_path', str(MDP.PRIVATE) + '/MIDL_REVIEWER_CONTROLS_20261109/data/synonly_train',
           '--val_data_path', str(E.VAL), '--batch_size', '128']
    if LR != 1e-5: cmd += ['--lr_override', {1e-4: '0.0001', 1e-3: '0.001', 1e-2: '0.01'}[LR]]
    return cmd, {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}


def stage1(s):
    out = STAGE1 / f'{BB}_SynNP_lr{LR:g}_seed{s}'
    ck = out / ('best_head.pth' if BB == 'dino' else 'best_model.pth')
    if (out / 'STAGE1_COMPLETE.json').exists(): return ck
    if out.exists(): raise RuntimeError(f'partial stage-1 output, not overwritten: {out}')
    gpu = E.gpu_claim() if BB == 'swin' else None
    try:
        cmd, env = stage1_cmd(s, out, gpu); out.mkdir(parents=True)
        E.save(out / 'CONFIG.json', {'command': cmd, 'trainer_sha256': E.sha(cmd[1]), 'started': E.now(), 'lr': LR, 'seed': s}, exclusive=True)
        log(f'START stage1 seed {s}')
        with (out / 'train.log').open('x') as f: r = subprocess.run(cmd, cwd=E.WS, env=env, stdout=f, stderr=subprocess.STDOUT)
    finally:
        if gpu is not None: E.gpu_release(gpu)
    if r.returncode: raise RuntimeError(f'stage1 exit {r.returncode}: {out}')
    assert ck.exists()
    E.save(out / 'STAGE1_COMPLETE.json', {'time': E.now(), 'checkpoint_sha256': E.sha(ck)}, exclusive=True)
    return ck


def eval_stage1(s, ck):
    """Test-evaluate the synthetic-only head as a reference row (reuses the study evaluators; decision already locked)."""
    out = ck.parent
    if (out / 'EVAL_COMPLETE.json').exists(): return
    if BB == 'swin':   # evaluator needs final_model.pth too; build from rc_head_final as in finish_training
        import torch
        c = torch.load(out / 'best_model.pth', map_location='cpu', weights_only=False)
        h = torch.load(out / 'rc_head_final.pt', map_location='cpu', weights_only=False)
        for k, v in h['head_state_dict'].items(): c['model_state_dict'][k] = v
        c['epoch'] = h['epoch']; torch.save(c, out / 'final_model.pth')
    (E.evaluate_dino if BB == 'dino' else E.evaluate_swin)({'output': str(out), 'backbone': BB, 'id': out.name})
    E.save(out / 'EVAL_COMPLETE.json', {'time': E.now(), 'decision_lock': str(LOCK), 'role': 'synthetic-only reference'}, exclusive=True)


def one(s):
    try:
        ck = stage1(s); eval_stage1(s, ck)
        j = E.job(BB, 'SynPre', LR, s, 'synpre_extension'); j['init_checkpoint'] = str(ck)
        if E.safe_train(j): E.evaluate(j, LOCK)
    except Exception as e:
        log(f'FAILED seed {s}: {e}')


if __name__ == '__main__':
    if BB == 'swin':   # wait for the main Swin branch so the extension never delays the Table-2 grid
        while not (E.ROOT / 'checks' / 'swin_BRANCH_FINISHED.json').exists():
            if E.stopped(): sys.exit('STOP');
            time.sleep(300)
    # stage-1 reproduction gate
    if BB == 'dino':
        g = E.RUNS / 'eps01_gates' / f'dino_SynNP_lr{LR:g}_seed42_GATE'
        if not (g / 'best_head.pth').exists():
            cmd, env = stage1_cmd(42, g); g.mkdir(parents=True)
            with (g / 'train.log').open('x') as f: assert subprocess.run(cmd, cwd=E.WS, env=env, stdout=f, stderr=subprocess.STDOUT).returncode == 0
        ref = E.SYNNP_INIT[('dino', LR)].format(s=42)
        new_m = json.load(open(g / 'training_metadata.json')); ref_m = json.load(open(Path(ref).parent / 'training_metadata.json'))
        ok = new_m['best_head_sha256'] == ref_m['best_head_sha256'] and new_m['selected_epoch_0based'] == ref_m['selected_epoch_0based']
    else:
        ref_cmd = json.load(open(str(MDP.RESULTS) + '/paper_final/lr_tuning_extension/swin_runs/SynOnlyNP_epsnone_lr1e-3_seed42/job.json'))['cmd']
        new_cmd, _ = stage1_cmd(42, Path('/x/SynOnlyNP_epsnone_lr1e-3_seed42'), 0)
        strip = lambda c: [a for i, a in enumerate(c[1:]) if c[i] not in ('--experiment_id', '--output_dir') and a not in (str(E.SCR / 'train_swin.py'),) and 'train_classifier_rc.py' not in a]
        ok = strip(ref_cmd) == strip(new_cmd); new_m = {'new': strip(new_cmd)}; ref_m = {'ref': strip(ref_cmd)}
    E.save(E.ROOT / 'checks' / f'SYNPRE_EXT_STAGE1_GATE_{BB}.json', {'PASS': ok, 'time': E.now(), 'detail': {**new_m, **ref_m} if BB == 'swin' else {'new_sha': new_m['best_head_sha256'], 'ref_sha': ref_m['best_head_sha256']}})
    if not ok: sys.exit('stage-1 gate FAILED')
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool: list(pool.map(one, SEEDS))
    E.save(E.ROOT / 'checks' / f'{BB}_SYNPRE_EXTENSION_FINISHED.json', {'time': E.now(), 'seeds': SEEDS, 'lr': LR})
    log('finished')
