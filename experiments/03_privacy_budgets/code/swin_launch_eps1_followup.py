#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: cd1f252973389322252fe59022e615026c5a7320b6aa564373a27ec35c2a5871
"""GPU launcher for the eps-1 follow-up to the lr-tuning extension (user spec 2026-11-13). Lane A = Swin-T, eps 1.
Derived from lr_tuning_extension/launcher/lrext_gpu_launcher.py (see LAUNCHER_CHANGES.diff). Same accepted recipe, instrumented
trainer, DP settings (q = 1/len(loader), sigma from make_private_with_epsilon, 300 epochs, C 1.0, delta 1e-4, RDP), checkpoint rule,
evaluation of the selected and final-epoch heads, lr-override check, STOP / race-fixed claims / sticky-GPU / SISA rules.
Changes:
  * runs go to eps1_followup/swin_runs; existing eps-1 runs (lr-extension) are read, never rewritten.
  * gate GE: Real eps1 seed42 lr1e-3 rerun must equal lr_tuning_extension/swin_runs/Real_eps1_lr1e-3_seed42
    (max |dp| = 0, identical eps history, same selected epoch), else STOP; nothing else starts before it passes.
  * v2 (2026-11-13, updated user spec): A3 includes MixedShuffled lr 1e-5 (no accepted eps-1 run exists) and the A3 decision uses
    {1e-5, 1e-4, 1e-3, 1e-2}; Lane C (Swin-T without classifier DP: RealNoDP / MixedNoDP x lr {1e-4, 1e-3, 1e-2} x s42-44, accepted
    A_INF / C_INF recipe = same flags without DP) with its own gate GC (RealNoDP s42 lr 1e-5 vs accepted A_INF_seed42); a failed GC
    stops lane C only. Own stop file STOP_v2 (STOP drains the v1 lanes). A claim whose owner died < 120 s ago is retried later
    instead of being skipped for good.
  * jobs in priority order: A1 (Real, RealMatched, Mixed @ 1e-2, s42-44), A2 (same arms @ 1e-3, s45-51),
    A3 (MixedShuffled @ 1e-4, 1e-3, 1e-2, s42-44), then the decided blocks:
      A1x: after A1 is complete, best lr per arm from {1e-5, 1e-4, 1e-3, 1e-2} by seed-mean VALIDATION benign AUPRC (s42-44);
           any arm whose best is 1e-2 also runs at 1e-2 for s45-51. Decision -> DECISION_A1_best_lr.json (timestamped).
      A4:  after A3 is complete, MixedShuffled best lr from {1e-4, 1e-3, 1e-2} (same rule) -> s45-51 at that lr.
           Decision -> DECISION_A3_shuffled_best_lr.json. Neither decision reads any test metric.
"""
import json, os, subprocess, sys, time, datetime
from pathlib import Path
import numpy as np
import torch

ROOT = Path('$MDP_RESULTS/paper_final/eps1_followup')
LREXT = Path('$MDP_RESULTS/paper_final/lr_tuning_extension/swin_runs')
L = ROOT / 'launcher'; LOG = L / 'launcher.log'; STOP = L / 'STOP_v2'; RUNS = ROOT / 'swin_runs'
BASE = '$MDP_WORKSPACE'
RC = BASE + '/analysis/midl_reviewer_controls_20261109'
PY = '$MDP_PYTHON'
TRAINER = RC + '/scripts/train_classifier_rc.py'
EVAL = BASE + '/src/evaluation/evaluate_classifier.py'
FOLD = '$MDP_DATA/clean_richard_stage1_v1'
VAL = '$MDP_DATA/cbis-ddsm/val'
CBIS, BCDR = '$MDP_DATA/cbis-ddsm/test', '$MDP_DATA/bcdr/test'
PD = '$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/data'
S2 = '$MDP_LEGACY_RESULTS/CLEAN_RICHARD_STAGE2_v1'
COMMON_NO_LR = ("--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 "
                "--weight_decay 0.00000001 --optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 "
                "--select_by_auprc --no_early_stopping --richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32").split()
DPF = "--enable_dp --delta 0.0001 --max_grad_norm 1.0 --dp_accountant rdp --dp_require_epsilon_near_target_for_selection".split()
ARMS = {  # arm -> (data args, batch size, DP?)  [Real/Mixed: Stage1/2 launchers; RealMatched: M1; MixedShuffled/SynOnly*/SynPre: reviewer-controls queue.sh]
    'Real': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 128, True),
    'Mixed': (['--data_path', f'{FOLD}/realsyn_train', '--val_data_path', VAL], 128, True),
    'RealMatched': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 34, True),
    'MixedShuffled': (['--data_path', f'{PD}/cperm_train', '--val_data_path', VAL], 128, True),
    'SynOnlyDP': (['--data_path', f'{PD}/synonly_train', '--val_data_path', VAL], 128, True),
    'SynOnlyNP': (['--data_path', f'{PD}/synonly_train', '--val_data_path', VAL], 128, False),
    'SynPreDPFT': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 128, True),
    'RealNoDP': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 128, False),    # = accepted A_INF recipe
    'MixedNoDP': (['--data_path', f'{FOLD}/realsyn_train', '--val_data_path', VAL], 128, False)}  # = accepted C_INF recipe
STORED_S2 = lambda arm, eps, s: f"{S2}/CLEAN_RICHARD_S2_{'real' if arm == 'Real' else 'realsyn'}_swin_refmlp_head_dp_eps{eps}_seed{s}"
LRTAG = {1e-5: '1e-5', 1e-4: '1e-4', 1e-3: '1e-3', 1e-2: '1e-2'}
SEEDS = (42, 43, 44)


def log(msg):
    line = f'{datetime.datetime.now():%Y-%m-%dT%H:%M:%S} [{LANE.lane}] {msg}'
    print(line, flush=True); open(LOG, 'a').write(line + '\n')


def rid(arm, eps, lr, seed):
    return f'{arm}_eps{eps}_lr{LRTAG[lr]}_seed{seed}'


GATES = [('GE', 'Real', 1, 1e-3, 42), ('GC', 'RealNoDP', 'none', 1e-5, 42)]
GATE_REF = {'GE': str(LREXT / 'Real_eps1_lr1e-3_seed42'), 'GC': '$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/runs/A_INF_seed42'}
S7 = tuple(range(45, 52))
A1 = [('A1', a, 1, 1e-2, s) for s in SEEDS for a in ('Real', 'RealMatched', 'Mixed')]
A2 = [('A2', a, 1, 1e-3, s) for s in S7 for a in ('Real', 'RealMatched', 'Mixed')]
A3 = [('A3', 'MixedShuffled', 1, lr, s) for lr in (1e-5, 1e-4, 1e-3, 1e-2) for s in SEEDS]
LC = [('C', a, 'none', lr, s) for lr in (1e-3, 1e-2, 1e-4) for s in SEEDS for a in ('RealNoDP', 'MixedNoDP')]


def done(j):
    return (RUNS / rid(*j[1:]) / 'test_metrics_final.json').exists()


def cand_dir(arm, lr, s):
    """run dir of an eps-1 candidate: new follow-up run if it exists here, else the lr-extension / accepted Stage-2 run"""
    if (RUNS / rid(arm, 1, lr, s) / 'test_metrics_final.json').exists():
        return RUNS / rid(arm, 1, lr, s)
    if lr == 1e-5 and arm in ('Real', 'Mixed'):
        return Path(STORED_S2(arm, 1, s))
    return LREXT / rid(arm, 1, lr, s)


def val_at_selected(run_dir):
    """validation benign AUPRC at the selected checkpoint: training_results.json val_auprc[test_metrics.json epoch]
    (the selection metric; identical to rc_selections.auprc_gate.val for instrumented runs)."""
    tr = json.load(open(Path(run_dir) / 'training_results.json')); ep = json.load(open(Path(run_dir) / 'test_metrics.json'))['epoch']
    return tr['val_auprc'][ep]


def decide(name, arms, lrs, prereq):
    f = L / name
    if f.exists():
        return json.loads(f.read_text())
    if not all(done(j) for j in prereq):
        return None
    val = {(a, lr): float(np.mean([val_at_selected(cand_dir(a, lr, s)) for s in SEEDS])) for a in arms for lr in lrs}
    best = {a: max(lrs, key=lambda lr: (val[(a, lr)], -lr)) for a in arms}
    out = {'rule': 'best lr per arm = highest seed-mean VALIDATION benign AUPRC at the selected checkpoint, seeds 42-44; '
                   'no test metric is read', 'candidates': [LRTAG[x] for x in lrs],
           'val_means': {f'{a}@{LRTAG[lr]}': v for (a, lr), v in val.items()},
           'val_sources': {f'{a}@{LRTAG[lr]}': [str(cand_dir(a, lr, s)) for s in SEEDS] for a in arms for lr in lrs},
           'best_lr': {a: LRTAG[best[a]] for a in arms}, 'decided_at': datetime.datetime.now().isoformat()}
    tmp = f.with_suffix('.tmp'); json.dump(out, open(tmp, 'w'), indent=1); os.replace(tmp, f); log(f'decision {name}: best_lr={out["best_lr"]}')   # atomic
    return out


def jobs():
    J = [GATES[0]] + A1 + A2 + A3
    d1 = decide('DECISION_A1_best_lr.json', ('Real', 'RealMatched', 'Mixed'), (1e-5, 1e-4, 1e-3, 1e-2), A1)
    if d1:
        J += [('A1x', a, 1, 1e-2, s) for a in ('Real', 'RealMatched', 'Mixed') if d1['best_lr'][a] == '1e-2' for s in S7]
    d3 = decide('DECISION_A3_shuffled_best_lr.json', ('MixedShuffled',), (1e-5, 1e-4, 1e-3, 1e-2), A3)
    if d3:
        lr = {v: k for k, v in LRTAG.items()}[d3['best_lr']['MixedShuffled']]
        J += [('A4', 'MixedShuffled', 1, lr, s) for s in S7]
    if gate_state('GC') is not False:          # lane C (no DP) runs after lane A in priority; a failed GC removes it
        J += [GATES[1]] + LC
    return J


def gate_state(g):
    """True / False from the gate's JSON, None if not (yet) checked"""
    j = [x for x in GATES if x[0] == g][0]
    f = RUNS / rid(*j[1:]) / 'GATE_REPRODUCTION_CHECK.json'
    try:
        return json.loads(f.read_text()).get('REPRODUCES') if f.exists() else None
    except ValueError:
        return None


def gate_ok(j=None):
    return gate_state('GC' if (j is not None and j[0] == 'C') else 'GE') is True


def claim(key):
    """atomic per-job claim shared by all lanes; a claim of a dead process is taken over"""
    c = L / 'claims' / key.replace('/', '__'); c.parent.mkdir(exist_ok=True)
    try:
        c.mkdir()
    except FileExistsError:
        try:
            pid = int((c / 'pid').read_text())
            os.kill(pid, 0); return False
        except (OSError, ValueError):
            # 2026-11-11 race fix: a lane that has just created the claim may not have written its pid yet;
            # treat a claim younger than 120 s as live instead of taking it over.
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


import argparse as _ap
_A = _ap.ArgumentParser(); _A.add_argument('--lane', default='A'); _A.add_argument('--gpu', type=int, default=1)
_A.add_argument('--wait_pid', type=int, default=None, help='start only after this pid (another launcher of this lane) has exited')
_A.add_argument('--dry_run', action='store_true', help='print the job list and the exact training commands; launch nothing')
LANE = _A.parse_known_args()[0]
STICKY = [LANE.gpu]


def pick_gpu():
    while True:
        if STOP.exists():
            return None
        st = gpu_state()
        order = [STICKY[0]] + [i for i in st if i != STICKY[0]]
        for i in order:
            if not st[i]['sisa'] and st[i]['free'] >= 8000:
                if i != STICKY[0]:
                    log(f'switching sticky GPU {STICKY[0]} -> {i} (sticky has SISA or <8 GB free)')
                    STICKY[0] = i
                return i
        time.sleep(120)


def run_job(block, arm, eps, lr, seed, gpu):
    data, bs, dp = ARMS[arm]
    r_id = rid(arm, eps, lr, seed)
    out = RUNS / r_id
    if (out / 'test_metrics_final.json').exists():
        log(f'SKIP finished {r_id}'); return out, True
    if (out / 'best_model.pth').exists():
        log(f'ABORT partial {r_id} exists'); return out, False
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    extra = []
    if arm == 'SynPreDPFT':
        extra = ['--pretrained_checkpoint', str(RUNS / rid('SynOnlyNP', 'none', lr, seed) / 'best_model.pth'), '--finetune_head_strategy', 'keep']
    dpflags = (DPF + ['--epsilon', str(eps)]) if dp else []
    # --richard_finetuning forces lr = 1e-5; the instrumented trainer's --lr_override is applied after those defaults.
    cmd = [PY, TRAINER, '--experiment_id', r_id, '--output_dir', str(out), '--seed', str(seed), *COMMON_NO_LR,
           '--learning_rate', '0.00001', *data, '--batch_size', str(bs), *dpflags, *extra] + (['--lr_override', f'{lr:g}'] if lr != 1e-5 else [])
    json.dump({'block': block, 'arm': arm, 'eps': eps, 'lr': lr, 'seed': seed, 'gpu': gpu, 'cmd': cmd, 'start': datetime.datetime.now().isoformat()},
              open(out / 'job.json', 'w'), indent=1)
    log(f'start {block} {r_id} on GPU {gpu}')
    t0 = time.time()
    r = subprocess.run(cmd, cwd=BASE, env=env, stdout=open(out / 'train.log', 'w'), stderr=subprocess.STDOUT)
    if r.returncode != 0 or not (out / 'best_model.pth').exists():
        log(f'FAILED train {r_id} rc={r.returncode}'); return out, False
    tl = (out / 'train.log').read_text(errors='ignore')
    lr_ok = (f'[rc] lr_override: 1e-05 -> {lr:g}' in tl) if lr != 1e-5 else ('lr_override' not in tl)
    json.dump({'lr_requested': lr, 'lr_override_confirmed_in_log': lr_ok}, open(out / 'LR_CHECK.json', 'w'))
    if not lr_ok:
        STOP.touch(); log(f'LR CHECK FAILED {r_id}: intended lr not confirmed in train.log -> STOP'); return out, False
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
    log(f'done {block} {r_id} train+eval {time.time() - t0:.0f}s eval_best_rc={r1.returncode} eval_final_rc={r2.returncode}')
    return out, r1.returncode == 0 and r2.returncode == 0


def gate_check(out, arm, eps):
    sys.path.insert(0, RC + '/scripts')
    from rc_stats import load_swin_preds
    g = 'GE' if arm == 'Real' else 'GC'; ref = GATE_REF[g]; mx = 0.0   # str (Path is not JSON-serialisable)
    for ds in ('cbis_ddsm', 'bcdr'):
        a, b = load_swin_preds(out, ds), load_swin_preds(ref, ds)
        assert sorted(a) == sorted(b)
        mx = max(mx, max(abs(a[k][1] - b[k][1]) for k in a))
    e_new = json.load(open(out / 'training_results.json')).get('epsilon'); e_old = json.load(open(Path(ref) / 'training_results.json')).get('epsilon')
    sel_new = json.load(open(out / 'test_metrics.json'))['epoch']; sel_old = json.load(open(Path(ref) / 'test_metrics.json'))['epoch']
    ok = mx == 0.0 and e_new == e_old and sel_new == sel_old
    res = {'gate': g, 'arm': arm, 'eps': eps, 'lr': 1e-3 if g == 'GE' else 1e-5, 'reference': ref, 'max_abs_prob_diff': mx, 'eps_history_identical': e_new == e_old,
           'selected_epoch_new_old': [sel_new, sel_old], 'REPRODUCES': ok}
    tmp = out / 'GATE_REPRODUCTION_CHECK.json.tmp'; json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, out / 'GATE_REPRODUCTION_CHECK.json')   # atomic
    log(f'GATE {g} {arm} eps{eps} s42: {res}')
    return ok


def dry_run():
    J = jobs(); print(f'{len(J)} jobs now (A1x / A4 appended after their validation-only decisions):')
    for block, arm, eps, lr, seed in J:
        data, bs, dp = ARMS[arm]
        cmd = ['--seed', str(seed), '--learning_rate', '0.00001', *data, '--batch_size', str(bs), *((DPF + ['--epsilon', str(eps)]) if dp else [])] + \
              (['--lr_override', f'{lr:g}'] if lr != 1e-5 else [])
        print(f'{block:4s} {rid(arm, eps, lr, seed):36s} ' + ' '.join(cmd).replace('$MDP_DATA/', '$D/').replace(PD, '$PD'))


def main():
    if LANE.dry_run:
        dry_run(); return
    L.mkdir(parents=True, exist_ok=True); RUNS.mkdir(parents=True, exist_ok=True)
    if LANE.wait_pid:
        log(f'lane {LANE.lane} waiting for pid {LANE.wait_pid} (Task-6 launcher of this lane) to exit')
        while True:
            try:
                os.kill(LANE.wait_pid, 0); time.sleep(120)
            except OSError:
                break
            if STOP.exists():
                log('STOP file present; halting'); return
    log(f'launcher start pid={os.getpid()} lane={LANE.lane} sticky GPU {STICKY[0]} (eps-1 follow-up, claims)')
    tried = set()
    while True:
        J = jobs()
        pending = [j for j in J if repr(j) not in tried and not done(j)]
        if not pending:
            unfinished = [j for j in J if not done(j)]
            if any(claim_alive(repr(j)) for j in unfinished):
                time.sleep(120); continue   # other lane still running a job (decided blocks wait for A1 / A3)
            if unfinished:
                log(f'queue exhausted with {len(unfinished)} unfinished job(s) (failed/aborted): {[rid(*j[1:]) for j in unfinished][:10]}')
            break
        runnable = [j for j in pending if (j in GATES or gate_ok(j))]
        if not runnable:
            time.sleep(120); continue
        j = runnable[0]
        key = repr(j)
        if not claim(key):
            if claim_alive(key):
                tried.add(key)            # another live lane runs it
            else:
                time.sleep(30)            # owner died < 120 s ago: retry later instead of skipping for good
            continue
        tried.add(key)
        if STOP.exists():
            log('STOP file present; halting'); return
        g = pick_gpu()
        if g is None:
            log('STOP file present; halting'); return
        block, arm, eps, lr, seed = j
        out, ok = run_job(block, arm, eps, lr, seed, g)
        if j in GATES:
            if not ok or not gate_check(out, arm, eps):
                if j[0] == 'GE':
                    STOP.touch(); log('GATE GE FAILED: reproduction mismatch -> STOP_v2 written, nothing further runs'); return
                log('GATE GC FAILED: reproduction mismatch -> lane C (no DP) removed from the queue, lane A continues')
    log('ALL DONE (queue empty)')


if __name__ == '__main__':
    main()
