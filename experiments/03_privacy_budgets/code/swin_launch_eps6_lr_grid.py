#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 0ab6a59fcf06e817f2f2d3e144f98c2a821a11958f811458a97a3d18c45f89ec
"""GPU launcher for paper_final Tasks 1 and 2 (approved 2026-11-11).

Recipe: the accepted Swin-T recipe through the instrumented trainer (analysis/midl_reviewer_controls_20261109/scripts/
train_classifier_rc.py = accepted trainer sha 08152e27 + logging-only instrumentation that also saves the final-epoch head;
REPLAY_M1 s42 was bit-identical to accepted M1 s42). COMMON / DPFLAGS / data paths are copied verbatim from rc_common.sh /
queue.sh. The only Task-1 change is --learning_rate.

GPU rule (user, 2026-11-11): never start on a GPU where a SISA process is running; stay on one GPU (sticky) so the other
remains available to SISA; SISA's own idle gate refuses any GPU my jobs occupy, so the two never share a GPU.
One training job at a time.

Order: GATE (Real 1e-5 s42, Mixed 1e-5 s42; predictions must equal the stored accepted runs) -> remaining Task-2 retrains
(Real/Mixed/Real-matched at 1e-5, final-epoch heads) -> Task-1 LR grid (36 runs). Touch STOP to halt between jobs.
Each job: train -> evaluate best_model.pth -> evaluate final-epoch head (head swapped into best_model.pth, as the
side-checkpoint evaluator does) -> per-image predictions saved for both.
"""
import json, os, subprocess, sys, time, datetime, csv
from pathlib import Path
import torch

ROOT = Path('$MDP_RESULTS/paper_final')
L = ROOT / 'launcher'; LOG = L / 'launcher.log'; STOP = L / 'STOP'
BASE = '$MDP_WORKSPACE'
RC = BASE + '/analysis/midl_reviewer_controls_20261109'
PY = '$MDP_PYTHON'
TRAINER = RC + '/scripts/train_classifier_rc.py'
EVAL = BASE + '/src/evaluation/evaluate_classifier.py'
FOLD = '$MDP_DATA/clean_richard_stage1_v1'
VAL = '$MDP_DATA/cbis-ddsm/val'
CBIS, BCDR = '$MDP_DATA/cbis-ddsm/test', '$MDP_DATA/bcdr/test'
PD = '$MDP_PRIVATE/MIDL_REVIEWER_CONTROLS_20261109/data'
COMMON_NO_LR = ("--model swin_t --pretrained --head_type ref_mlp --freeze_backbone --unfreeze_last_n 1 --epochs 300 "
                "--weight_decay 0.00000001 --optimizer adamw --label_smoothing 0.1 --simple_augmentation --normalize_05 "
                "--select_by_auprc --no_early_stopping --richard_finetuning --device cuda --num_workers 4 --max_physical_batch_size 32").split()
DP6 = "--enable_dp --delta 0.0001 --max_grad_norm 1.0 --dp_accountant rdp --dp_require_epsilon_near_target_for_selection --epsilon 6".split()
ARMS = {  # arm -> (data args, batch size)  [accepted A/C: Stage1 launcher; M1: M1 launcher; CPERM: reviewer-controls queue.sh]
    'Real': ([f'--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 128),
    'Mixed': (['--data_path', f'{FOLD}/realsyn_train', '--val_data_path', VAL], 128),
    'RealMatched': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 34),
    'MixedShuffled': (['--data_path', f'{PD}/cperm_train', '--val_data_path', VAL], 128)}
STORED = {('Real', 42): '$MDP_LEGACY_RESULTS/CLEAN_RICHARD_STAGE1_v1/CLEAN_RICHARD_S1_real_swin_refmlp_head_dp_eps6_seed42',
          ('Mixed', 42): '$MDP_LEGACY_RESULTS/CLEAN_RICHARD_STAGE1_v1/CLEAN_RICHARD_S1_realsyn_swin_refmlp_head_dp_eps6_seed42'}
LRTAG = {1e-5: '1e-5', 1e-4: '1e-4', 1e-3: '1e-3', 1e-2: '1e-2'}

def log(msg):
    line = f'{datetime.datetime.now():%Y-%m-%dT%H:%M:%S} [{LANE.lane}] {msg}'
    print(line, flush=True); open(LOG, 'a').write(line + '\n')

EXTRA = L / 'queue_extra.json'   # re-read before every job: {"arms": {name: [data_args, bs]}, "jobs": [...]}

def load_extra():
    if not EXTRA.exists():
        return {}, []
    x = json.loads(EXTRA.read_text())
    return {k: (v[0], v[1]) for k, v in x.get('arms', {}).items()}, x.get('jobs', [])

def jobs():
    J = [('task2_retrain_final_epoch', 'Real', 1e-5, 42), ('task2_retrain_final_epoch', 'Mixed', 1e-5, 42)]  # gate
    J += [('task2_retrain_final_epoch', a, 1e-5, s) for a in ('Real', 'Mixed', 'RealMatched') for s in (42, 43, 44) if not (s == 42 and a != 'RealMatched')]
    J += [('task1_lr_check', a, lr, s) for lr in (1e-4, 1e-3, 1e-2) for a in ('Real', 'Mixed', 'RealMatched', 'MixedShuffled') for s in (42, 43, 44)]
    arms, extra = load_extra()
    ARMS.update(arms)
    for e in extra:
        J.append(tuple(e) if isinstance(e, list) else e)
    return J

def gate_ok():
    ok = True
    for arm in ('Real', 'Mixed'):
        f = ROOT / 'task2_retrain_final_epoch' / 'runs' / f'{arm}_lr1e-5_eps6_seed42' / 'GATE_REPRODUCTION_CHECK.json'
        ok &= f.exists() and json.loads(f.read_text()).get('REPRODUCES') is True
    return ok

def requirement_met(j):
    if isinstance(j, dict):
        return all(Path(r).exists() for r in j.get('requires', []))
    req = json.loads(EXTRA.read_text()).get('arm_requires', {}).get(j[1]) if EXTRA.exists() else None
    return req is None or Path(req).exists()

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
            pass
    (c / 'pid').write_text(str(os.getpid())); return True

def done(j):
    if isinstance(j, dict):
        return Path(j['done_file']).exists()
    task, arm, lr, seed = j
    return (ROOT / task / 'runs' / f'{arm}_lr{LRTAG[lr]}_eps6_seed{seed}' / 'test_metrics_final.json').exists()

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
_A.add_argument('--wait_pid', type=int, default=None, help='start only after this pid (SISA launcher) has exited')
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

def run_job(task, arm, lr, seed, gpu):
    data, bs = ARMS[arm]
    rid = f'{arm}_lr{LRTAG[lr]}_eps6_seed{seed}'
    out = ROOT / task / 'runs' / rid
    if (out / 'test_metrics_final.json').exists():
        log(f'SKIP finished {task}/{rid}'); return out, True
    if (out / 'best_model.pth').exists():
        log(f'ABORT partial {task}/{rid} exists'); return out, False
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    # --richard_finetuning forces lr = 1e-5 (apply_richard_finetuning_defaults); the instrumented trainer's --lr_override
    # is applied after those defaults (as in the reviewer-controls M1 LR grid). --learning_rate stays at the accepted value.
    cmd = [PY, TRAINER, '--experiment_id', rid, '--output_dir', str(out), '--seed', str(seed), *COMMON_NO_LR,
           '--learning_rate', '0.00001', *data, '--batch_size', str(bs), *DP6] + (['--lr_override', f'{lr:g}'] if lr != 1e-5 else [])
    json.dump({'task': task, 'arm': arm, 'lr': lr, 'seed': seed, 'gpu': gpu, 'cmd': cmd, 'start': datetime.datetime.now().isoformat()},
              open(out / 'job.json', 'w'), indent=1)
    log(f'start {task}/{rid} on GPU {gpu}')
    t0 = time.time()
    r = subprocess.run(cmd, cwd=BASE, env=env, stdout=open(out / 'train.log', 'w'), stderr=subprocess.STDOUT)
    if r.returncode != 0 or not (out / 'best_model.pth').exists():
        log(f'FAILED train {task}/{rid} rc={r.returncode}'); return out, False
    tl = (out / 'train.log').read_text(errors='ignore')
    lr_ok = (f'[rc] lr_override: 1e-05 -> {lr:g}' in tl) if lr != 1e-5 else ('lr_override' not in tl)
    json.dump({'lr_requested': lr, 'lr_override_confirmed_in_log': lr_ok}, open(out / 'LR_CHECK.json', 'w'))
    if not lr_ok:
        STOP.touch(); log(f'LR CHECK FAILED {task}/{rid}: intended lr not confirmed in train.log -> STOP'); return out, False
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
    log(f'done {task}/{rid} train+eval {time.time() - t0:.0f}s eval_best_rc={r1.returncode} eval_final_rc={r2.returncode}')
    return out, r1.returncode == 0 and r2.returncode == 0

def run_cmd_job(j, gpu):
    """{"type": "cmd", "task": ..., "id": ..., "cmd": [...], "done_file": abs path}; runs on the chosen GPU."""
    od = ROOT / j['task'] / 'cmd_jobs' / j['id']; od.mkdir(parents=True, exist_ok=True)
    if Path(j['done_file']).exists():
        log(f"SKIP finished cmd {j['task']}/{j['id']}"); return True
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)}
    json.dump({**j, 'gpu': gpu, 'start': datetime.datetime.now().isoformat()}, open(od / 'job.json', 'w'), indent=1)
    log(f"start cmd {j['task']}/{j['id']} on GPU {gpu}")
    t0 = time.time()
    r = subprocess.run(j['cmd'], cwd=j.get('cwd', BASE), env=env, stdout=open(od / 'stdout.log', 'w'), stderr=subprocess.STDOUT)
    ok = r.returncode == 0 and Path(j['done_file']).exists()
    log(f"{'done' if ok else 'FAILED'} cmd {j['task']}/{j['id']} rc={r.returncode} {time.time() - t0:.0f}s")
    return ok

def gate_check(out, arm):
    sys.path.insert(0, RC + '/scripts')
    from rc_stats import load_swin_preds
    mx = 0.0
    for ds in ('cbis_ddsm', 'bcdr'):
        a, b = load_swin_preds(out, ds), load_swin_preds(STORED[(arm, 42)], ds)
        assert sorted(a) == sorted(b)
        mx = max(mx, max(abs(a[k][1] - b[k][1]) for k in a))
    e_new = json.load(open(out / 'training_results.json'))['epsilon']; e_old = json.load(open(Path(STORED[(arm, 42)]) / 'training_results.json'))['epsilon']
    sel_new = json.load(open(out / 'test_metrics.json'))['epoch']; sel_old = json.load(open(Path(STORED[(arm, 42)]) / 'test_metrics.json'))['epoch']
    ok = mx == 0.0 and e_new == e_old and sel_new == sel_old
    res = {'arm': arm, 'max_abs_prob_diff': mx, 'eps_history_identical': e_new == e_old, 'selected_epoch_new_old': [sel_new, sel_old], 'REPRODUCES': ok}
    json.dump(res, open(out / 'GATE_REPRODUCTION_CHECK.json', 'w'), indent=1)
    log(f'GATE {arm} s42: {res}')
    return ok

def main():
    L.mkdir(parents=True, exist_ok=True)
    if LANE.wait_pid:
        log(f'lane {LANE.lane} waiting for pid {LANE.wait_pid} (SISA launcher) to exit')
        while True:
            try:
                os.kill(LANE.wait_pid, 0); time.sleep(120)
            except OSError:
                break
            if STOP.exists():
                log('STOP file present; halting'); return
    log(f'launcher start pid={os.getpid()} lane={LANE.lane} sticky GPU {STICKY[0]} (dynamic queue, claims)')
    tried = set()
    while True:
        J = jobs()
        gates = J[:2]
        pending = [j for j in J if repr(j) not in tried and not done(j)]
        if not pending:
            break
        runnable = [j for j in pending if requirement_met(j) and (j in gates or gate_ok())]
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
        if isinstance(j, dict) and j.get('type') == 'cmd':
            run_cmd_job(j, g); continue
        task, arm, lr, seed = j
        out, ok = run_job(task, arm, lr, seed, g)
        if j in gates:
            if not ok or not gate_check(out, arm):
                STOP.touch(); log('GATE FAILED: reproduction mismatch -> STOP written, nothing further runs'); return
    log('ALL DONE (queue empty)')

if __name__ == '__main__':
    main()
