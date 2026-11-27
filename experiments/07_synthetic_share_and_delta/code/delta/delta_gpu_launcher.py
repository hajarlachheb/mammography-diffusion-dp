#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: c104242f2854750db5ce22a2b94b5658733b47af3724f8ba483328c5a7753de8
"""GPU launcher for the delta ablation (user approved 2026-11-12: eps 6 fixed, lr 1e-3, delta in {1e-5, 1e-6, 1e-7},
arms Real / Mixed / RealMatched, seeds 42-44; delta 1e-4 = the existing Task-1 lr-1e-3 runs, reused).
Derived from lr_tuning_extension/launcher/lrext_gpu_launcher.py (see LAUNCHER_CHANGES.diff). Same accepted Swin-T recipe,
instrumented trainer, evaluation of the selected and final-epoch heads, STOP / claim (race-fixed) / sticky-GPU / SISA rules.
Changes:
  * job = (block, arm, delta, seed) at eps 6, lr 1e-3; run id = <arm>_eps6_delta<d>_lr1e-3_seed<s>; DP flags use --delta <d>
    (sigma recalibrated by make_private_with_epsilon for each delta; q, steps, C, epochs, selection rule unchanged).
  * gate GD: rerun Real eps6 lr1e-3 delta1e-4 seed42 through THIS launcher; predictions, eps history and selected epoch must
    equal the Task-1 run task1_lr_check/runs/Real_lr1e-3_eps6_seed42, else STOP. Nothing else starts before it passes.
  * lr check as before (log must contain "[rc] lr_override: 1e-05 -> 0.001"); additionally the delta check: the training
    log must report the requested delta and training_results must record it; failure -> STOP.
  * no P2b / P3 / P4 / SynPre logic.
"""
import json, os, subprocess, sys, time, datetime
from pathlib import Path
import numpy as np
import torch

ROOT = Path('$MDP_RESULTS/paper_final/delta_ablation')
L = ROOT / 'launcher'; LOG = L / 'launcher.log'; STOP = L / 'STOP'; RUNS = ROOT / 'swin_runs'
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
DPF = "--enable_dp --max_grad_norm 1.0 --dp_accountant rdp --dp_require_epsilon_near_target_for_selection".split()
ARMS = {  # arm -> (data args, batch size, DP?)  [Real/Mixed: Stage1/2 launchers; RealMatched: M1; MixedShuffled/SynOnly*/SynPre: reviewer-controls queue.sh]
    'Real': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 128, True),
    'Mixed': (['--data_path', f'{FOLD}/realsyn_train', '--val_data_path', VAL], 128, True),
    'RealMatched': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 34, True),
    'MixedShuffled': (['--data_path', f'{PD}/cperm_train', '--val_data_path', VAL], 128, True),
    'SynOnlyDP': (['--data_path', f'{PD}/synonly_train', '--val_data_path', VAL], 128, True),
    'SynOnlyNP': (['--data_path', f'{PD}/synonly_train', '--val_data_path', VAL], 128, False),
    'SynPreDPFT': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 128, True)}
TASK1_REF = '$MDP_RESULTS/paper_final/task1_lr_check/runs/Real_lr1e-3_eps6_seed42'
DTAG = {1e-4: '1e-4', 1e-5: '1e-5', 1e-6: '1e-6', 1e-7: '1e-7'}
EPS, LR = 6, 1e-3
LRTAG = {1e-5: '1e-5', 1e-4: '1e-4', 1e-3: '1e-3', 1e-2: '1e-2'}
SEEDS = (42, 43, 44)


def log(msg):
    line = f'{datetime.datetime.now():%Y-%m-%dT%H:%M:%S} [{LANE.lane}] {msg}'
    print(line, flush=True); open(LOG, 'a').write(line + '\n')


def rid(arm, delta, seed):
    return f'{arm}_eps{EPS}_delta{DTAG[delta]}_lr{LRTAG[LR]}_seed{seed}'


GATES = [('GD', 'Real', 1e-4, 42)]
PD_JOBS = [('D', a, d, s) for d in (1e-5, 1e-6, 1e-7) for s in SEEDS for a in ('Real', 'Mixed', 'RealMatched')]


def done(j):
    return (RUNS / rid(*j[1:]) / 'test_metrics_final.json').exists()


def jobs():
    return list(GATES) + PD_JOBS


def gate_ok():
    f = RUNS / rid('Real', 1e-4, 42) / 'GATE_REPRODUCTION_CHECK.json'
    return f.exists() and json.loads(f.read_text()).get('REPRODUCES') is True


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
        order = [STICKY[0]]   # user 2026-11-12: delta ablation runs on GPU 1 only (no switching)
        for i in order:
            if not st[i]['sisa'] and st[i]['free'] >= 8000:
                if i != STICKY[0]:
                    log(f'switching sticky GPU {STICKY[0]} -> {i} (sticky has SISA or <8 GB free)')
                    STICKY[0] = i
                return i
        time.sleep(120)


def run_job(block, arm, delta, seed, gpu):
    data, bs, dp = ARMS[arm]
    r_id = rid(arm, delta, seed); lr = LR
    out = RUNS / r_id
    if (out / 'test_metrics_final.json').exists():
        log(f'SKIP finished {r_id}'); return out, True
    if (out / 'best_model.pth').exists():
        log(f'ABORT partial {r_id} exists'); return out, False
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    extra = []
    dpflags = DPF + ['--delta', f'{delta:g}', '--epsilon', str(EPS)]
    # --richard_finetuning forces lr = 1e-5; the instrumented trainer's --lr_override is applied after those defaults.
    cmd = [PY, TRAINER, '--experiment_id', r_id, '--output_dir', str(out), '--seed', str(seed), *COMMON_NO_LR,
           '--learning_rate', '0.00001', *data, '--batch_size', str(bs), *dpflags, *extra] + (['--lr_override', f'{lr:g}'] if lr != 1e-5 else [])
    json.dump({'block': block, 'arm': arm, 'eps': EPS, 'delta': delta, 'lr': lr, 'seed': seed, 'gpu': gpu, 'cmd': cmd, 'start': datetime.datetime.now().isoformat()},
              open(out / 'job.json', 'w'), indent=1)
    log(f'start {block} {r_id} on GPU {gpu}')
    t0 = time.time()
    r = subprocess.run(cmd, cwd=BASE, env=env, stdout=open(out / 'train.log', 'w'), stderr=subprocess.STDOUT)
    if r.returncode != 0 or not (out / 'best_model.pth').exists():
        log(f'FAILED train {r_id} rc={r.returncode}'); return out, False
    tl = (out / 'train.log').read_text(errors='ignore')
    lr_ok = (f'[rc] lr_override: 1e-05 -> {lr:g}' in tl) if lr != 1e-5 else ('lr_override' not in tl)
    tr = json.load(open(out / 'training_results.json'))
    d_ok = (f'δ={delta}' in tl or f'δ={delta:g}' in tl) and tr.get('rc_args', {}).get('delta') == delta
    json.dump({'lr_requested': lr, 'lr_override_confirmed_in_log': lr_ok, 'delta_requested': delta, 'delta_confirmed_in_log_and_results': d_ok,
               'sigma': (tr.get('rc_dp_setup') or {}).get('noise_multiplier'), 'eps_full_run': tr['epsilon'][-1]}, open(out / 'LR_CHECK.json', 'w'))
    if not lr_ok or not d_ok:
        STOP.touch(); log(f'LR/DELTA CHECK FAILED {r_id} (lr_ok={lr_ok}, delta_ok={d_ok}) -> STOP'); return out, False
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


def gate_check(out):
    sys.path.insert(0, RC + '/scripts')
    from rc_stats import load_swin_preds
    ref = TASK1_REF; mx = 0.0
    for ds in ('cbis_ddsm', 'bcdr'):
        a, b = load_swin_preds(out, ds), load_swin_preds(ref, ds)
        assert sorted(a) == sorted(b)
        mx = max(mx, max(abs(a[k][1] - b[k][1]) for k in a))
    e_new = json.load(open(out / 'training_results.json'))['epsilon']; e_old = json.load(open(Path(ref) / 'training_results.json'))['epsilon']
    sel_new = json.load(open(out / 'test_metrics.json'))['epoch']; sel_old = json.load(open(Path(ref) / 'test_metrics.json'))['epoch']
    ok = mx == 0.0 and e_new == e_old and sel_new == sel_old
    res = {'arm': 'Real', 'eps': EPS, 'delta': 1e-4, 'lr': LR, 'reference': ref, 'max_abs_prob_diff': mx, 'eps_history_identical': e_new == e_old,
           'selected_epoch_new_old': [sel_new, sel_old], 'REPRODUCES': ok}
    json.dump(res, open(out / 'GATE_REPRODUCTION_CHECK.json', 'w'), indent=1)
    log(f'GATE GD Real eps6 delta1e-4 lr1e-3 s42: {res}')
    return ok


def dry_run():
    J = jobs(); print(f'{len(J)} jobs:')
    for block, arm, delta, seed in J:
        data, bs, dp = ARMS[arm]
        cmd = ['--seed', str(seed), '--learning_rate', '0.00001', *data, '--batch_size', str(bs), *DPF, '--delta', f'{delta:g}', '--epsilon', str(EPS),
               '--lr_override', f'{LR:g}']
        print(f'{block:3s} {rid(arm, delta, seed):40s} ' + ' '.join(cmd).replace('$MDP_DATA/', '$D/'))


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
    log(f'launcher start pid={os.getpid()} lane={LANE.lane} sticky GPU {STICKY[0]} (delta ablation, claims)')
    tried = set()
    while True:
        J = jobs()
        pending = [j for j in J if repr(j) not in tried and not done(j)]
        if not pending:
            unfinished = [j for j in J if not done(j)]
            if any(claim_alive(repr(j)) for j in unfinished):
                time.sleep(120); continue   # other lane still running a job
            if unfinished:
                log(f'queue exhausted with {len(unfinished)} unfinished job(s) (failed/aborted): {[rid(*j[1:]) for j in unfinished][:10]}')
            break
        runnable = [j for j in pending if (j in GATES or gate_ok())]
        if not runnable:
            time.sleep(120); continue
        j = runnable[0]
        key = repr(j)
        if not claim(key):
            tried.add(key); continue
        tried.add(key)
        if STOP.exists():
            log('STOP file present; halting'); return
        g = pick_gpu()
        if g is None:
            log('STOP file present; halting'); return
        block, arm, delta, seed = j
        out, ok = run_job(block, arm, delta, seed, g)
        if j in GATES:
            if not ok or not gate_check(out):
                STOP.touch(); log('GATE FAILED: reproduction mismatch -> STOP written, nothing further runs'); return
    log('ALL DONE (queue empty)')


if __name__ == '__main__':
    main()
