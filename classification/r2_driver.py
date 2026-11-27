#!/usr/bin/env python3
"""Reviewer-2 new runs (2026-11-26). Usage: r2_driver.py swin|dino

Item 6  eps=0.1, delta=1e-4, LR 1e-3, seeds 42-51:
        Matched  = Real records with the Mixed DP schedule (batch 34 -> q=1/33, 9,900 steps; = accepted RealMatched / DINOV3_M1_real_bs34)
        Shuffled = Mixed with the 3,000 synthetic labels permuted (same permutation file as CPERM; Swin cperm_train, DINO --arm cperm)
        Filler   = 1,104 real + 3,000 VinDr-Mammo crops (R3a pool), Mixed schedule (Swin r3a_train, DINO VinDr feature blob)
Item 7  DINOv3 Real and Mixed at eps=1, LR 1e-3, seeds 45-51.
Item 8  VinDr-Pretrain at eps=1, LR 1e-3, seeds 45-51 (stage-1 heads from reviewer_q345 q5_stage1).
LR fixed a priori by the request (DECISION_LOCK.json), no search. Pipeline = eps01_study (frozen trainers, accounting, evaluator),
ROOT/RUNS redirected here. Gates: eps=1 seed-42 reproduction of an accepted run for every new arm that has one."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), '_')))))
import mdp_paths as MDP  # public release: all server paths come from environment variables (see mdp_paths.py)
import sys, json, os, time, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eps01_study as E

BB = sys.argv[1]; assert BB in ('swin', 'dino')
E.ROOT = Path(str(MDP.WS) + '/analysis/reviewer2_20261126')
E.RUNS = Path(str(MDP.RESULTS) + '/reviewer2_20261126')
PF = Path(str(MDP.RESULTS) + '/paper_final')
Q345 = Path(str(MDP.RESULTS) + '/reviewer_q345_20261126')
VINDR_FEAT = Q345 / 'features' / 'dinov3_vindr_synonly_features.pt'
CPERM = str(MDP.PRIVATE) + '/MIDL_REVIEWER_CONTROLS_20261109/data/cperm_train'
R3A = str(PF / 'eps1_reviewer_controls/data/r3a_train')
LR = 1e-3; SEEDS = list(range(42, 52)); EXT = list(range(45, 52))
LOCK = E.ROOT / 'DECISION_LOCK.json'
E.EXPECTED.update({'Matched': (1104, 9900), 'Shuffled': (4104, 9900), 'Filler': (4104, 9900)})
BASE = {'Matched': 'Real', 'Shuffled': 'Mixed', 'Filler': 'Mixed'}

_ST = {}
def _status(j, state, **extra):
    with E.LOCK:
        _ST[j['id']] = {'state': state, 'updated': E.now(), **extra}; E.save(E.ROOT / f'STATUS_{BB}.json', _ST)
E.status = _status
_log = E.log
def log(s): _log(f'[r2 {BB}] {s}')

for name in ['train_swin.py', 'train_dino.py', 'accepted_evaluator.py', 'features']:
    p = E.FEATURE if name == 'features' else E.SCR / name
    assert E.sha(p) == E.FREEZE[name], (name, E.sha(p))
if not LOCK.exists():
    try: E.save(LOCK, {'created': E.now(), 'lr': LR, 'rule': 'LR 1e-3 fixed by the reviewer request for all new arms; no LR search, no test-based choice',
                       'test_results_used': False}, exclusive=True)
    except FileExistsError: pass

_orig_cmd = E.command
def command(j, gpu=None):
    r = j['route']; cmd, env = _orig_cmd({**j, 'route': BASE.get(r, r)}, gpu)
    if r == 'Matched': cmd[cmd.index('--batch_size') + 1] = '34'
    if j['backbone'] == 'dino':
        if r == 'Shuffled': cmd[cmd.index('--arm') + 1] = 'cperm'
        if r == 'Filler': cmd[cmd.index('--features') + 1] = str(VINDR_FEAT)
    else:
        if r == 'Shuffled': cmd[cmd.index('--data_path') + 1] = CPERM
        if r == 'Filler': cmd[cmd.index('--data_path') + 1] = R3A
    return cmd, env
E.command = command

# several Swin jobs per GPU (frozen backbone, small memory); claim = least-loaded GPU with >= 8 GB free and < SLOTS jobs
SLOTS = 3; _load = {}
def gpu_claim():
    import subprocess
    while True:
        if E.stopped(): raise RuntimeError('STOP requested')
        with E.GPU_LOCK:
            r = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
            avail = sorted(((_load.get(int(l.split(',')[0]), 0), -int(l.split(',')[1]), int(l.split(',')[0])) for l in r.stdout.splitlines() if l.strip()))
            for n, negfree, i in avail:
                if -negfree >= E.GPU_MIN_FREE_MB and n < SLOTS:
                    _load[i] = n + 1; return i
        time.sleep(60)
def gpu_release(i):
    with E.GPU_LOCK: _load[i] = max(0, _load.get(i, 1) - 1)
E.gpu_claim, E.gpu_release = gpu_claim, gpu_release


def ck_name(): return 'best_head.pth' if BB == 'dino' else 'best_model.pth'


def cperm_check(j):
    """DINO Shuffled: the trainer must report exactly 1,480 synthetic labels changed (= Swin CPERM permutation)."""
    if BB != 'dino' or j['route'] != 'Shuffled': return True
    m = re.search(r'cperm: (\d+) synthetic labels changed', (Path(j['output']) / 'train.log').read_text())
    ok = bool(m) and int(m.group(1)) == 1480
    E.save(Path(j['output']) / 'CPERM_CHECK.json', {'n_changed': int(m.group(1)) if m else None, 'expected': 1480, 'PASS': ok})
    return ok


def run(j):
    try:
        if E.safe_train(j):
            if not cperm_check(j): raise RuntimeError('cperm label-change check failed')
            E.evaluate(j, LOCK)
    except Exception as e: log(f'FAILED {j["id"]}: {e}')


def gates():
    refs = {'dino': [('Matched', PF / 'eps1_followup/dinov3_runs/DINOV3_M1_real_bs34_eps1_lr1e-3_seed42'),
                     ('Real', PF / 'eps1_followup/dinov3_runs/DINOV3_real_eps1_lr1e-3_seed42'),
                     ('Mixed', PF / 'eps1_followup/dinov3_runs/DINOV3_realsyn_eps1_lr1e-3_seed42')],
            'swin': [('Matched', PF / 'lr_tuning_extension/swin_runs/RealMatched_eps1_lr1e-3_seed42'),
                     ('Shuffled', PF / 'eps1_followup/swin_runs/MixedShuffled_eps1_lr1e-3_seed42'),
                     ('Filler', PF / 'eps1_reviewer_controls/runs/R3/FillerReal_eps1_lr1e-3_seed42')]}[BB]
    js = []
    for route, ref in refs:
        g = E.job(BB, route, LR, 42, 'gate', eps=1, out_root=E.RUNS / 'gates'); g['reference'] = str(ref); js.append(g)
    with ThreadPoolExecutor(max_workers=3) as pool: res = list(pool.map(E.gate, js))
    return dict(zip([r for r, _ in refs], res))


def vindrpre(s):
    init = Q345 / 'q5_stage1' / f'{BB}_VinDrNP_lr0.001_seed{s}' / ck_name()
    assert (init.parent / 'STAGE1_COMPLETE.json').exists(), init
    j = E.job(BB, 'SynPre', LR, s, 'item8', eps=1, out_root=E.RUNS / 'item8')
    j['id'] = f'{BB}_VinDrPre_eps1_lr0.001_seed{s}'; j['output'] = str(E.RUNS / 'item8' / j['id']); j['init_checkpoint'] = str(init)
    run(j)


if __name__ == '__main__':
    G = gates(); log('gates ' + json.dumps(G))
    E.save(E.ROOT / 'checks' / f'GATES_{BB}.json', {'time': E.now(), 'results': G})
    jobs = []
    for route in ['Matched', 'Shuffled', 'Filler']:
        if G.get(route, True) is False: log(f'{route}: gate failed -> not run'); continue
        jobs += [E.job(BB, route, LR, s, 'item6', eps=0.1, out_root=E.RUNS / 'item6') for s in SEEDS]
    if BB == 'dino' and G['Real'] and G['Mixed']:
        jobs += [E.job(BB, route, LR, s, 'item7', eps=1, out_root=E.RUNS / 'item7') for route in ['Real', 'Mixed'] for s in EXT]
    tasks = [(run, j) for j in jobs] + [(vindrpre, s) for s in EXT]
    E.save(E.ROOT / f'JOBS_{BB}.json', {'time': E.now(), 'jobs': [j['id'] for j in jobs] + [f'{BB}_VinDrPre_eps1_lr0.001_seed{s}' for s in EXT]})
    with ThreadPoolExecutor(max_workers=6 if BB == 'swin' else 5) as pool:
        list(pool.map(lambda t: t[0](t[1]), tasks))
    E.save(E.ROOT / 'checks' / f'{BB}_FINISHED.json', {'time': E.now()})
    log('finished')
