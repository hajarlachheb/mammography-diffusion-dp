#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: aa1a8c4ef64e16210d6779770e82644d2667a1b6d1b742be096db343738a419a
"""GPU launcher for the reviewer controls of the eps-1 result (user spec 2026-11-13, follow-up to eps1_followup_20261113_v2).
Derived from eps1_followup/launcher/eps1_gpu_launcher.py (see LAUNCHER_CHANGES.diff). Unchanged: accepted recipe (COMMON_NO_LR),
DP flags (q = 1/len(loader), sigma from make_private_with_epsilon, 300 epochs, delta 1e-4, RDP), checkpoint rule (max validation
benign AUPRC with eps in [0.75, 1.05] x target), evaluation of the selected and final-epoch heads with the accepted evaluator,
lr-override check, STOP file, race-fixed claims, sticky GPU, SISA rule.
Changes:
  * trainer = scripts/train_classifier_r.py (= train_classifier_rc.py + opt-in flags, see scripts/TRAINER_CHANGES.diff).
  * jobs are dicts; runs go to runs/<LANE>/<run id>; accepted runs are read, never rewritten.
  * one gate per lane (bit-identical rerun of an accepted run through this launcher: max |dp| = 0 on the selected AND final heads,
    identical eps history, same selected epoch). No job of a lane starts before its gate passed; a failed gate writes STOP.
  * lanes are switched on in launcher/ENABLED.json (re-read every loop), so a lane whose inputs are not ready does not block others.
  * Lane R1: the validation folder is SEL (half of the CBIS-DDSM test patients); the grid runs are trained WITHOUT evaluation; the
    test evaluation of those runs is deferred until DECISION_R1_best_lr.json exists (so nothing on REP / BCDR exists on disk before
    the lr decision). The eps window rule stays.
  * Lane R2: --r_step_log; after each run the predictions (selected + final head), eps history and selected epoch are compared with
    the accepted run; any difference writes STOP_R2 and removes the lane.
  * Lane R5: --max_grad_norm C; joint (C, lr) decision per arm from validation only.
  * v2: stop file is STOP_v2 (STOP drains the v1 workers); claim fix (see main).
  * v3: Lane R7 (Real + MCGAN, eps {1, 6, 60} x lr {1e-5, 1e-4, 1e-3, 1e-2} x seeds 42-44), evaluation deferred until DECISION_R7_best_lr.json.
  * Decisions (validation / SEL benign AUPRC at the selected checkpoint, seeds 42-44) are written atomically and never read a test metric.
"""
import json, os, subprocess, sys, time, datetime, argparse
from pathlib import Path
import numpy as np
import torch

ROOT = Path('$MDP_RESULTS/paper_final/eps1_reviewer_controls')
FU = Path('$MDP_RESULTS/paper_final/eps1_followup/swin_runs')
LREXT = Path('$MDP_RESULTS/paper_final/lr_tuning_extension/swin_runs')
T1 = Path('$MDP_RESULTS/paper_final/task1_lr_check/runs')
RCRUNS = Path('$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/runs')
L = ROOT / 'launcher'; LOG = L / 'launcher.log'; STOP = L / 'STOP_v2'; RUNS = ROOT / 'runs'; DATA = ROOT / 'data'
BASE = '$MDP_WORKSPACE'
RC = BASE + '/analysis/midl_reviewer_controls_20261109'
PY = '$MDP_PYTHON'
TRAINER = str(ROOT / 'scripts/train_classifier_r.py')
EVAL = BASE + '/src/evaluation/evaluate_classifier.py'
FOLD = '$MDP_DATA/clean_richard_stage1_v1'
VAL = '$MDP_DATA/cbis-ddsm/val'
SEL = str(DATA / 'r1_sel')
CBIS, BCDR = '$MDP_DATA/cbis-ddsm/test', '$MDP_DATA/bcdr/test'
COMMON_NO_LR = ("--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 "
                "--weight_decay 0.00000001 --optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 "
                "--select_by_auprc --no_early_stopping --richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32").split()
DPF = "--enable_dp --delta 0.0001 --dp_accountant rdp --dp_require_epsilon_near_target_for_selection".split()
ARMS = {  # arm -> (training folder, batch size, DP?)
    'Real': (f'{FOLD}/real_train', 128, True),
    'Mixed': (f'{FOLD}/realsyn_train', 128, True),
    'RealMatched': (f'{FOLD}/real_train', 34, True),
    'RealNoDP': (f'{FOLD}/real_train', 128, False),
    'MixedNoDP': (f'{FOLD}/realsyn_train', 128, False),
    'FillerReal': (str(DATA / 'r3a_train'), 128, True),          # R3a: 1,104 real + 3,000 non-synthetic labelled mammography patches
    'FillerNull': (str(DATA / 'r3b_train'), 128, True),          # R3b: 1,104 real + 3,000 out-of-domain images, balanced random labels
    'MixedClassMatched': (str(DATA / 'r4a_train'), 128, True),   # R4a: 1,104 real + 1,500 syn benign + 1,360 syn malignant
    'RealClassWeighted': (f'{FOLD}/real_train', 128, True),      # R4b: Real + class weights (flag from launcher/R4B_CONFIG.json)
    'RealMCGAN': (str(DATA / 'r7_train'), 128, True)}            # R7: 1,104 real + 3,000 MCGAN patches (1,500 / 1,500) of the reference work
for _f in sorted(L.glob('ARMS_EXTRA*.json')):                    # lanes added later (R7 / R8) register their arms here
    ARMS.update({k: tuple(v) for k, v in json.loads(_f.read_text()).items()})
LRTAG = {1e-5: '1e-5', 1e-4: '1e-4', 1e-3: '1e-3', 1e-2: '1e-2', 1e-1: '1e-1'}
TAGLR = {v: k for k, v in LRTAG.items()}
SEEDS = (42, 43, 44); S7 = tuple(range(45, 52))
GRID = (1e-3, 1e-2, 1e-4)


def log(msg):
    line = f'{datetime.datetime.now():%Y-%m-%dT%H:%M:%S} [{W.worker}] {msg}'
    print(line, flush=True); open(LOG, 'a').write(line + '\n')


def J(lane, block, arm, eps, lr, seed, C=1.0, val=VAL, extra=(), defer=None, gate_ref=None):
    rid = ('GATE_' if gate_ref else '') + f'{arm}_eps{eps}_lr{LRTAG[lr]}' + (f'_C{C:g}' if C != 1.0 else '') + f'_seed{seed}'
    return {'lane': lane, 'block': block, 'arm': arm, 'eps': eps, 'lr': lr, 'seed': seed, 'C': C, 'val': val, 'extra': list(extra),
            'defer': defer, 'gate_ref': gate_ref, 'rid': rid, 'dir': str(RUNS / lane / rid)}


GATE_DP_REF = str(LREXT / 'Real_eps1_lr1e-3_seed42')            # the accepted eps-1 follow-up run (GE reference)
GATE_NP_REF = str(FU / 'RealNoDP_epsnone_lr1e-2_seed42')         # accepted no-DP run for Lane R6


def gate(lane):
    if lane == 'R6':
        return J(lane, 'GATE', 'RealNoDP', 'none', 1e-2, 42, gate_ref=GATE_NP_REF)
    return J(lane, 'GATE', 'Real', 1, 1e-3, 42, gate_ref=GATE_DP_REF)


def enabled():
    try:
        return json.loads((L / 'ENABLED.json').read_text())
    except (OSError, ValueError):
        return {}


def trained(j):
    return (Path(j['dir']) / 'TRAIN_DONE.json').exists()


def evaluated(j):
    return (Path(j['dir']) / 'test_metrics_final.json').exists()


def done(j):
    if j['defer'] and not (L / j['defer']).exists():
        return trained(j)
    return evaluated(j)


def val_sel(run_dir):
    """selection metric at the selected checkpoint (benign AUPRC on the run's validation folder, inside the eps window); no test metric"""
    tr = json.load(open(Path(run_dir) / 'training_results.json'))
    rs = tr.get('rc_selections', {}).get('auprc_gate')
    if rs is not None:
        return rs['val']
    return tr['val_auprc'][json.load(open(Path(run_dir) / 'test_metrics.json'))['epoch']]


def write_decision(name, out):
    f = L / name; out['decided_at'] = datetime.datetime.now().isoformat()
    tmp = f.with_suffix('.tmp'); json.dump(out, open(tmp, 'w'), indent=1); os.replace(tmp, f)
    log(f'decision {name}: {out.get("best_lr") or out.get("best_setting")}')
    return out


def decide_lr(name, lane, arms, lrs, prereq, metric_name, extra_sources=None):
    """best lr per arm = highest seed-mean selection metric at the selected checkpoint, seeds 42-44 (ties -> lower lr)"""
    f = L / name
    if f.exists():
        return json.loads(f.read_text())
    if not all(trained(j) for j in prereq):
        return None
    src = lambda a, lr, s: (extra_sources or {}).get((a, lr, s)) or str(RUNS / lane / f'{a}_eps{prereq[0]["eps"]}_lr{LRTAG[lr]}_seed{s}')
    val = {(a, lr): float(np.mean([val_sel(src(a, lr, s)) for s in SEEDS])) for a in arms for lr in lrs}
    best = {a: max(lrs, key=lambda lr: (val[(a, lr)], -lr)) for a in arms}
    return write_decision(name, {
        'rule': f'best lr per arm = highest seed-mean {metric_name} at the selected checkpoint (eps window rule), seeds 42-44; no test metric is read',
        'candidates': [LRTAG[x] for x in sorted(lrs)], 'val_means': {f'{a}@{LRTAG[lr]}': v for (a, lr), v in val.items()},
        'val_sources': {f'{a}@{LRTAG[lr]}': [src(a, lr, s) for s in SEEDS] for a in arms for lr in lrs},
        'best_lr': {a: LRTAG[best[a]] for a in arms},
        'best_at_grid_edge': {a: best[a] in (min(lrs), max(lrs)) for a in arms}})


def acc_c1(arm, lr, s):
    """accepted C = 1 eps-1 run dir (follow-up run if it exists, else the lr-extension run)"""
    d = FU / f'{arm}_eps1_lr{LRTAG[lr]}_seed{s}'
    return str(d if (d / 'training_results.json').exists() else LREXT / f'{arm}_eps1_lr{LRTAG[lr]}_seed{s}')


def jobs():
    en = enabled(); out = []
    order = [l for l in ('R1', 'R3', 'R2', 'R4', 'R6', 'R5', 'R7', 'R8') if any(en.get(k) for k in en if k.startswith(l))]
    out += [gate(l) for l in order]
    if en.get('R1'):
        g = [J('R1', 'R1_grid', a, 1, lr, s, val=SEL, defer='DECISION_R1_best_lr.json') for lr in GRID for s in SEEDS for a in ('Real', 'RealMatched', 'Mixed')]
        out += g
        d = decide_lr('DECISION_R1_best_lr.json', 'R1', ('Real', 'RealMatched', 'Mixed'), GRID, g, 'SEL (held-out half of CBIS-DDSM test) benign AUPRC')
        if d:
            out += [J('R1', 'R1_seeds', a, 1, TAGLR[d['best_lr'][a]], s, val=SEL) for s in S7 for a in ('Real', 'RealMatched', 'Mixed')]
    for key, arm, dec in (('R3A', 'FillerReal', 'DECISION_R3A_best_lr.json'),):
        if en.get(key):
            g = [J('R3', key + '_grid', arm, 1, lr, s) for lr in GRID for s in SEEDS]; out += g
            d = decide_lr(dec, 'R3', (arm,), GRID, g, 'validation benign AUPRC')
            if d:
                out += [J('R3', key + '_seeds', arm, 1, TAGLR[d['best_lr'][arm]], s) for s in S7]
    if en.get('R2'):
        out += [J('R2', 'R2', a, e, 1e-3, s, extra=['--r_step_log', '@OUT@/r2_step_log.npz']) for e in (1, 6) for s in SEEDS for a in ('Real', 'RealMatched', 'Mixed')
                if not (L / 'STOP_R2').exists()]
    for key, arm, dec, extra in (('R4A', 'MixedClassMatched', 'DECISION_R4A_best_lr.json', []), ('R4B', 'RealClassWeighted', 'DECISION_R4B_best_lr.json', None)):
        if en.get(key):
            if extra is None:
                extra = json.loads((L / 'R4B_CONFIG.json').read_text())['flags']
            g = [J('R4', key + '_grid', arm, 1, lr, s, extra=extra) for lr in GRID for s in SEEDS]; out += g
            d = decide_lr(dec, 'R4', (arm,), GRID, g, 'validation benign AUPRC')
            if d:
                out += [J('R4', key + '_seeds', arm, 1, TAGLR[d['best_lr'][arm]], s, extra=extra) for s in S7]
    if en.get('R6'):
        g = [J('R6', 'R6', a, 'none', 1e-1, s) for s in SEEDS for a in ('RealNoDP', 'MixedNoDP')]; out += g
        if all(trained(j) for j in g) and not (L / 'DECISION_R6_best_lr.json').exists():
            lrs = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
            src = lambda a, lr, s: (str(RUNS / 'R6' / f'{a}_epsnone_lr1e-1_seed{s}') if lr == 1e-1 else
                                    str(RCRUNS / f"{'A' if a == 'RealNoDP' else 'C'}_INF_seed{s}") if lr == 1e-5 else str(FU / f'{a}_epsnone_lr{LRTAG[lr]}_seed{s}'))
            val = {(a, lr): float(np.mean([val_sel(src(a, lr, s)) for s in SEEDS])) for a in ('RealNoDP', 'MixedNoDP') for lr in lrs}
            best = {a: max(lrs, key=lambda lr: (val[(a, lr)], -lr)) for a in ('RealNoDP', 'MixedNoDP')}
            write_decision('DECISION_R6_best_lr.json', {
                'rule': 'best lr per arm = highest seed-mean validation benign AUPRC at the selected checkpoint, seeds 42-44; no test metric is read',
                'candidates': [LRTAG[x] for x in lrs], 'val_means': {f'{a}@{LRTAG[lr]}': v for (a, lr), v in val.items()},
                'val_sources': {f'{a}@{LRTAG[lr]}': [src(a, lr, s) for s in SEEDS] for a in ('RealNoDP', 'MixedNoDP') for lr in lrs},
                'best_lr': {a: LRTAG[best[a]] for a in best}, 'best_at_grid_edge': {a: best[a] in (1e-5, 1e-1) for a in best},
                'lr_1e-1_wins': {a: best[a] == 1e-1 for a in best}})
    if en.get('R5'):
        CS = (0.1, 0.5, 5.0)
        g = [J('R5', 'R5_grid', a, 1, lr, s, C=c) for c in CS for lr in GRID for s in SEEDS for a in ('Real', 'Mixed')]; out += g
        f = L / 'DECISION_R5_best_setting.json'
        if f.exists():
            d = json.loads(f.read_text())
        elif all(trained(j) for j in g):
            src = lambda a, c, lr, s: acc_c1(a, lr, s) if c == 1.0 else str(RUNS / 'R5' / f'{a}_eps1_lr{LRTAG[lr]}_C{c:g}_seed{s}')
            val = {(a, c, lr): float(np.mean([val_sel(src(a, c, lr, s)) for s in SEEDS])) for a in ('Real', 'Mixed') for c in (1.0,) + CS for lr in GRID}
            best = {a: max([(c, lr) for c in (1.0,) + CS for lr in GRID], key=lambda k: (val[(a,) + k], k[0] == 1.0, -k[1])) for a in ('Real', 'Mixed')}
            d = write_decision('DECISION_R5_best_setting.json', {
                'rule': 'best (C, lr) per arm = highest seed-mean validation benign AUPRC at the selected checkpoint, seeds 42-44, over C {0.1, 0.5, 1 (accepted), 5} x lr {1e-4, 1e-3, 1e-2}; ties -> C = 1, then lower lr; no test metric is read',
                'val_means': {f'{a}@C{c:g}@{LRTAG[lr]}': v for (a, c, lr), v in val.items()},
                'val_sources': {f'{a}@C{c:g}@{LRTAG[lr]}': [src(a, c, lr, s) for s in SEEDS] for (a, c, lr) in val},
                'best_setting': {a: {'C': best[a][0], 'lr': LRTAG[best[a][1]]} for a in best},
                'best_C_changed_from_1': {a: best[a][0] != 1.0 for a in best},
                'best_at_grid_edge': {a: {'C': best[a][0] in (0.1, 5.0), 'lr': best[a][1] in (1e-4, 1e-2)} for a in best}})
        else:
            d = None
        if d and any(d['best_C_changed_from_1'].values()):
            for a in ('Real', 'Mixed'):
                b = d['best_setting'][a]
                if (b['C'], b['lr']) != (1.0, '1e-3'):     # (C 1, lr 1e-3) seeds 45-51 already exist as accepted runs
                    out += [J('R5', 'R5_seeds', a, 1, TAGLR[b['lr']], s, C=b['C']) for s in S7]
    if en.get('R7'):   # v3 (user decision 2026-11-13 evening): full grid; test evaluation deferred until the per-eps lr decision exists
        R7LR = (1e-3, 1e-2, 1e-4, 1e-5); dn = 'DECISION_R7_best_lr.json'
        g = [J('R7', 'R7_grid', 'RealMCGAN', e, lr, s, defer=dn) for e in (1, 6, 60) for lr in R7LR for s in SEEDS]; out += g
        if not (L / dn).exists() and all(trained(j) for j in g):
            val = {(e, lr): float(np.mean([val_sel(RUNS / 'R7' / f'RealMCGAN_eps{e}_lr{LRTAG[lr]}_seed{s}') for s in SEEDS])) for e in (1, 6, 60) for lr in R7LR}
            best = {e: max(R7LR, key=lambda lr: (val[(e, lr)], -lr)) for e in (1, 6, 60)}
            write_decision(dn, {'rule': 'tuned lr per eps = highest seed-mean VALIDATION benign AUPRC at the selected checkpoint (eps window rule), seeds 42-44; '
                                        'written before any test evaluation of a Lane R7 grid run exists on disk; no test metric is read',
                                'candidates': [LRTAG[x] for x in sorted(R7LR)], 'val_means': {f'eps{e}@{LRTAG[lr]}': v for (e, lr), v in val.items()},
                                'best_lr': {f'eps{e}': LRTAG[best[e]] for e in best}, 'best_at_grid_edge': {f'eps{e}': best[e] in (1e-5, 1e-2) for e in best},
                                'test_evaluations_on_disk_at_decision': len(list((RUNS / 'R7').glob('RealMCGAN_*/test_metrics.json')))})
    for f in sorted(L.glob('JOBS_EXTRA*.json')):           # optional lanes (R7 / R8 / R3b) append explicit job lists here
        for x in json.loads(f.read_text()):
            if en.get(x.pop('enable_key')):
                out.append(J(**x))
    return out


def gate_state(lane):
    f = Path(gate(lane)['dir']) / 'GATE_REPRODUCTION_CHECK.json'
    try:
        return json.loads(f.read_text()).get('REPRODUCES') if f.exists() else None
    except ValueError:
        return None


def claim(key):
    """atomic per-job claim shared by all workers; a claim of a dead process is taken over"""
    c = L / 'claims' / key.replace('/', '__'); c.parent.mkdir(exist_ok=True)
    try:
        c.mkdir()
    except FileExistsError:
        try:
            pid = int((c / 'pid').read_text())
            os.kill(pid, 0); return False
        except (OSError, ValueError):
            if time.time() - c.stat().st_mtime < 120:
                return False
    (c / 'pid').write_text(str(os.getpid())); return True


def claim_alive(key):
    c = L / 'claims' / key.replace('/', '__') / 'pid'
    try:
        os.kill(int(c.read_text()), 0); return True
    except (OSError, ValueError):
        return False


def gpu_state():
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    g = {}
    for l in q.strip().splitlines():
        i, u, f = [x.strip() for x in l.split(',')]; g[u] = {'index': int(i), 'free': int(f), 'sisa': False}
    a = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout
    for l in a.strip().splitlines():
        if not l.strip():
            continue
        pid, u = [x.strip() for x in l.split(',')]
        try:
            cmd = open(f'/proc/{pid}/cmdline', 'rb').read().decode(errors='ignore')
        except OSError:
            cmd = ''
        if 'sisa' in cmd.lower() and u in g:
            g[u]['sisa'] = True
    return {v['index']: v for v in g.values()}


_A = argparse.ArgumentParser(); _A.add_argument('--worker', default='w0'); _A.add_argument('--gpu', type=int, default=1)
_A.add_argument('--dry_run', action='store_true')
W = _A.parse_known_args()[0]
STICKY = [W.gpu]


def pick_gpu():
    while True:
        if STOP.exists():
            return None
        st = gpu_state()
        for i in [STICKY[0]] + [i for i in st if i != STICKY[0]]:
            if not st[i]['sisa'] and st[i]['free'] >= 8000:
                if i != STICKY[0]:
                    log(f'switching sticky GPU {STICKY[0]} -> {i} (sticky has SISA or <8 GB free)'); STICKY[0] = i
                return i
        time.sleep(120)


def build_cmd(j):
    data, bs, dp = ARMS[j['arm']]; out = j['dir']; lr = j['lr']
    dpflags = (DPF + ['--max_grad_norm', f"{j['C']:g}" if j['C'] != 1.0 else '1.0', '--epsilon', str(j['eps'])]) if dp else []
    extra = [x.replace('@OUT@', out) for x in j['extra']]
    return [PY, TRAINER, '--experiment_id', j['rid'], '--output_dir', out, '--seed', str(j['seed']), *COMMON_NO_LR, '--learning_rate', '0.00001',
            '--data_path', data, '--val_data_path', j['val'], '--batch_size', str(bs), *dpflags, *extra] + (['--lr_override', f'{lr:g}'] if lr != 1e-5 else [])


def evaluate(j, env):
    out = Path(j['dir'])
    ev = [PY, EVAL, '--test_data_cbis', CBIS, '--test_data_bcdr', BCDR, '--model', 'swin_t', '--device', 'cuda', '--batch_size', '128',
          '--normalize_05', '--positive_class', 'both', '--save_predictions']
    r1 = subprocess.run(ev + ['--checkpoint', str(out / 'best_model.pth'), '--output_file', str(out / 'test_metrics.json')], cwd=BASE, env=env,
                        stdout=open(out / 'eval.log', 'w'), stderr=subprocess.STDOUT)
    base = torch.load(out / 'best_model.pth', map_location='cpu', weights_only=False)
    h = torch.load(out / 'rc_head_final.pt', map_location='cpu', weights_only=False)
    ck = dict(base); sd = dict(base['model_state_dict'])
    for k, v in h['head_state_dict'].items():
        assert k in sd and sd[k].shape == v.shape, k
        sd[k] = v
    ck['model_state_dict'] = sd; ck['epoch'] = h['epoch']; ck['epsilon'] = h.get('epsilon'); ck['rc_criterion'] = 'final'
    fdir = out / 'final_epoch'; fdir.mkdir(exist_ok=True); tmp = fdir / 'tmp_final_full.pth'; torch.save(ck, tmp)
    r2 = subprocess.run(ev + ['--checkpoint', str(tmp), '--output_file', str(fdir / 'test_metrics.json')], cwd=BASE, env=env,
                        stdout=open(fdir / 'eval.log', 'w'), stderr=subprocess.STDOUT)
    tmp.unlink()
    if r1.returncode == 0 and r2.returncode == 0:
        os.replace(fdir / 'test_metrics.json', out / 'test_metrics_final.json')
    return r1.returncode, r2.returncode


def run_job(j, gpu):
    out = Path(j['dir']); r_id = j['rid']; lr = j['lr']
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    if evaluated(j):
        log(f'SKIP finished {j["lane"]}/{r_id}'); return True
    t0 = time.time()
    if not trained(j):
        if (out / 'best_model.pth').exists() or (out / 'train.log').exists():
            log(f'ABORT partial {j["lane"]}/{r_id} exists'); return False
        out.mkdir(parents=True, exist_ok=True)
        cmd = build_cmd(j)
        json.dump({**j, 'gpu': gpu, 'cmd': cmd, 'start': datetime.datetime.now().isoformat()}, open(out / 'job.json', 'w'), indent=1)
        log(f'start {j["block"]} {j["lane"]}/{r_id} on GPU {gpu}')
        r = subprocess.run(cmd, cwd=BASE, env=env, stdout=open(out / 'train.log', 'w'), stderr=subprocess.STDOUT)
        if r.returncode != 0 or not (out / 'best_model.pth').exists() or not (out / 'rc_head_final.pt').exists():
            log(f'FAILED train {j["lane"]}/{r_id} rc={r.returncode}'); return False
        tl = (out / 'train.log').read_text(errors='ignore')
        lr_ok = (f'[rc] lr_override: 1e-05 -> {lr:g}' in tl) if lr != 1e-5 else ('lr_override' not in tl)
        json.dump({'lr_requested': lr, 'lr_override_confirmed_in_log': lr_ok}, open(out / 'LR_CHECK.json', 'w'))
        if not lr_ok:
            STOP.touch(); log(f'LR CHECK FAILED {r_id}: intended lr not confirmed in train.log -> STOP'); return False
        json.dump({'train_seconds': time.time() - t0, 'finished': datetime.datetime.now().isoformat()}, open(out / 'TRAIN_DONE.json', 'w'))
        if j['defer'] and not (L / j['defer']).exists():
            log(f'done {j["block"]} {j["lane"]}/{r_id} train {time.time() - t0:.0f}s (test evaluation deferred until {j["defer"]} exists)')
            return True
    rc1, rc2 = evaluate(j, env)
    log(f'done {j["block"]} {j["lane"]}/{r_id} train+eval {time.time() - t0:.0f}s eval_best_rc={rc1} eval_final_rc={rc2}')
    return rc1 == 0 and rc2 == 0


def compare(out, ref):
    """bit-identity of a rerun with an accepted run: selected + final head predictions, eps history, selected epoch"""
    sys.path.insert(0, RC + '/scripts')
    from rc_stats import load_swin_preds
    out, ref = Path(out), Path(ref); mx = 0.0; mxf = None
    for ds in ('cbis_ddsm', 'bcdr'):
        a, b = load_swin_preds(out, ds), load_swin_preds(ref, ds)
        assert sorted(a) == sorted(b)
        mx = max(mx, max(abs(a[k][1] - b[k][1]) for k in a))
        if (ref / 'final_epoch' / f'predictions_{ds}_test_metrics.csv').exists():
            a, b = load_swin_preds(out / 'final_epoch', ds), load_swin_preds(ref / 'final_epoch', ds)
            mxf = max(mxf or 0.0, max(abs(a[k][1] - b[k][1]) for k in a))
    e_new = json.load(open(out / 'training_results.json')).get('epsilon'); e_old = json.load(open(ref / 'training_results.json')).get('epsilon')
    sel_new = json.load(open(out / 'test_metrics.json'))['epoch']; sel_old = json.load(open(ref / 'test_metrics.json'))['epoch']
    ok = mx == 0.0 and (mxf in (None, 0.0)) and e_new == e_old and sel_new == sel_old
    return {'reference': str(ref), 'max_abs_prob_diff_selected_head': mx, 'max_abs_prob_diff_final_head': mxf, 'eps_history_identical': e_new == e_old,
            'selected_epoch_new_old': [sel_new, sel_old], 'REPRODUCES': ok}


def write_json(path, obj):
    tmp = Path(str(path) + '.tmp'); json.dump(obj, open(tmp, 'w'), indent=1); os.replace(tmp, path)


def r2_ref(j):
    return LREXT / f"{j['arm']}_eps1_lr1e-3_seed{j['seed']}" if j['eps'] == 1 else T1 / f"{j['arm']}_lr1e-3_eps6_seed{j['seed']}"


def main():
    if W.dry_run:
        for j in jobs():
            print(f"{j['block']:10s} {j['lane']}/{j['rid']:44s} done={done(j)}  " + ' '.join(build_cmd(j)[9 + len(COMMON_NO_LR):]))
        return
    (L / 'claims').mkdir(parents=True, exist_ok=True); RUNS.mkdir(parents=True, exist_ok=True)
    log(f'worker start pid={os.getpid()} sticky GPU {STICKY[0]}')
    tried = set()
    while True:
        if STOP.exists():
            log('STOP file present; halting'); return
        Jl = jobs()
        # v2 (2026-11-13 16:45): one claim per run; only a DEFERRED run gets a second (eval) claim after its training. In v1 the key of
        # every run flipped to '#eval' once trained, so a second worker could evaluate a run its trainer was still evaluating.
        key = lambda j: f"{j['lane']}/{j['rid']}#" + ('eval' if (j['defer'] and trained(j)) else 'run')
        pending = [j for j in Jl if not done(j) and key(j) not in tried]
        runnable = [j for j in pending if j['gate_ref'] or gate_state(j['lane']) is True]
        if not runnable:
            if not (L / 'KEEP_ALIVE').exists() and not any(claim_alive(key(j)) for j in Jl if not done(j)):
                left = [j['lane'] + '/' + j['rid'] for j in Jl if not done(j)]
                if left:
                    log(f'queue exhausted with {len(left)} unfinished job(s): {left[:10]}')
                break
            time.sleep(60); continue
        j = runnable[0]; k = key(j)
        if not claim(k):
            if claim_alive(k):
                tried.add(k)
            else:
                time.sleep(30)
            continue
        tried.add(k)
        g = pick_gpu()
        if g is None:
            log('STOP file present; halting'); return
        ok = run_job(j, g)
        if j['gate_ref']:
            res = None
            if ok:
                res = {'gate_for_lane': j['lane'], 'arm': j['arm'], 'eps': j['eps'], 'lr': j['lr'], 'seed': j['seed'], 'trainer': TRAINER, **compare(j['dir'], j['gate_ref'])}
                write_json(Path(j['dir']) / 'GATE_REPRODUCTION_CHECK.json', res); log(f'GATE {j["lane"]}: {res}')
            if not ok or not res['REPRODUCES']:
                STOP.touch(); log(f'GATE {j["lane"]} FAILED: reproduction mismatch -> STOP written, nothing further starts'); return
        elif ok and j['lane'] == 'R2' and evaluated(j):
            res = compare(j['dir'], r2_ref(j)); write_json(Path(j['dir']) / 'R2_BIT_IDENTITY_CHECK.json', res)
            log(f'R2 bit-identity {j["rid"]}: {res}')
            if not res['REPRODUCES']:
                (L / 'STOP_R2').touch(); log('R2 VIOLATION: logging changed the trajectory -> STOP_R2 written, lane R2 stops')
    log('worker exit (queue empty)')


if __name__ == '__main__':
    main()
