#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 7fc441c35c9daaf88dc49e649d24489abf51ed43de5298e3444a2afecd6cdb44
"""GPU launcher for the lr-tuning extension (plan approved 2026-11-11; GPU launch only after explicit go-ahead).
Derived from paper_final/launcher/paper_final_gpu_launcher.py (Tasks 1/2). Same accepted Swin-T recipe through the
instrumented trainer (train_classifier_rc.py = accepted trainer sha 08152e27 + logging-only instrumentation), same
evaluation of the selected checkpoint and of the final-epoch head, same STOP / claim / sticky-GPU / SISA rules.

Changes vs the Task-1 launcher (see LAUNCHER_CHANGES.diff):
  * job key gains eps: (block, arm, eps, lr, seed); run id = <arm>_eps<eps>_lr<lr>_seed<seed>; DP flags use --epsilon <eps>.
  * new arms SynOnlyDP (synthetic only, DP), SynOnlyNP (synthetic only, no DP: no DP flags, exactly as Phase B SYNONLY_NP),
    SynPreDPFT (real data, DP, --pretrained_checkpoint = the SAME-seed, SAME-lr SynOnlyNP run's best_model.pth,
    --finetune_head_strategy keep; waits for that run).
  * gates G1 (Real eps1 s42 lr1e-5) and G2 (Mixed eps60 s42 lr1e-5): per-image predictions, eps history and selected epoch
    must equal the stored accepted Stage-2 runs, else STOP. Nothing else starts before both pass.
  * lr check for every lr != 1e-5 (log must contain "[rc] lr_override: 1e-05 -> <lr>"); for lr 1e-5 the log must not
    contain an override; failure -> STOP.
  * P2b (RealMatched at eps 1 / 60, lr 1e-5/1e-4/1e-3, seeds 42-44) is CONDITIONAL, decided per eps once all P2 jobs of that
    eps are done (P2B_DECISION_eps<eps>.json). Rule (user, 2026-11-11): best lr per arm = highest seed-mean VALIDATION benign
    AUPRC at the selected checkpoint (candidates: every lr run for that arm and eps, incl. the accepted 1e-5 Stage-2 runs);
    then Mixed - Real test AUROC at those lrs; RUN if on CBIS-DDSM or BCDR the seed-mean difference is > 0 AND >= 2/3 seeds
    are > 0. Otherwise "NOT RUN (no gain to explain)". Test metrics are used only for this run/no-run decision, never for
    lr or checkpoint selection.
  * each lane waits for its Task-6 launcher (pid) to exit, so P5 finishes first and no GPU is doubly used.
"""
import json, os, subprocess, sys, time, datetime
from pathlib import Path
import numpy as np
import torch

ROOT = Path('$MDP_RESULTS/paper_final/lr_tuning_extension')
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
DPF = "--enable_dp --delta 0.0001 --max_grad_norm 1.0 --dp_accountant rdp --dp_require_epsilon_near_target_for_selection".split()
ARMS = {  # arm -> (data args, batch size, DP?)  [Real/Mixed: Stage1/2 launchers; RealMatched: M1; MixedShuffled/SynOnly*/SynPre: reviewer-controls queue.sh]
    'Real': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 128, True),
    'Mixed': (['--data_path', f'{FOLD}/realsyn_train', '--val_data_path', VAL], 128, True),
    'RealMatched': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 34, True),
    'MixedShuffled': (['--data_path', f'{PD}/cperm_train', '--val_data_path', VAL], 128, True),
    'SynOnlyDP': (['--data_path', f'{PD}/synonly_train', '--val_data_path', VAL], 128, True),
    'SynOnlyNP': (['--data_path', f'{PD}/synonly_train', '--val_data_path', VAL], 128, False),
    'SynPreDPFT': (['--data_path', f'{FOLD}/real_train', '--val_data_path', VAL], 128, True)}
STORED_S2 = lambda arm, eps, s: f"{S2}/CLEAN_RICHARD_S2_{'real' if arm == 'Real' else 'realsyn'}_swin_refmlp_head_dp_eps{eps}_seed{s}"
LRTAG = {1e-5: '1e-5', 1e-4: '1e-4', 1e-3: '1e-3', 1e-2: '1e-2'}
SEEDS = (42, 43, 44)


def log(msg):
    line = f'{datetime.datetime.now():%Y-%m-%dT%H:%M:%S} [{LANE.lane}] {msg}'
    print(line, flush=True); open(LOG, 'a').write(line + '\n')


def rid(arm, eps, lr, seed):
    return f'{arm}_eps{eps}_lr{LRTAG[lr]}_seed{seed}'


GATES = [('G1', 'Real', 1, 1e-5, 42), ('G2', 'Mixed', 60, 1e-5, 42)]
P2 = [('P2', a, e, lr, s) for e, lr in ((1, 1e-3), (60, 1e-3), (1, 1e-4), (60, 1e-4), (60, 1e-2)) for s in SEEDS for a in ('Real', 'Mixed')]
P3 = [('P3', a, 6, 1e-3, s) for s in range(45, 52) for a in ('Real', 'Mixed', 'RealMatched', 'MixedShuffled')]
P4 = [('P4', 'SynOnlyNP', 'none', 1e-3, s) for s in SEEDS] + [('P4', 'SynOnlyDP', 6, 1e-3, s) for s in SEEDS] + \
     [('P4', 'SynPreDPFT', 6, 1e-3, s) for s in SEEDS]
P2B = lambda e: [('P2b', 'RealMatched', e, lr, s) for lr in (1e-5, 1e-4, 1e-3) for s in SEEDS]


def done(j):
    return (RUNS / rid(*j[1:]) / 'test_metrics_final.json').exists()


def p2_done(eps):
    return all(done(j) for j in P2 if j[2] == eps)


def val_at_selected(run_dir):
    """validation benign AUPRC at the selected checkpoint: training_results.json val_auprc[test_metrics.json epoch]
    (the selection metric; identical to rc_selections.auprc_gate.val for instrumented runs)."""
    tr = json.load(open(Path(run_dir) / 'training_results.json')); ep = json.load(open(Path(run_dir) / 'test_metrics.json'))['epoch']
    return tr['val_auprc'][ep]


def test_auroc(run_dir):
    t = json.load(open(Path(run_dir) / 'test_metrics.json'))
    return {ds: t['datasets'][ds]['malignant']['auc_roc'] for ds in ('cbis_ddsm', 'bcdr')}


def p2b_decision(eps):
    f = L / f'P2B_DECISION_eps{eps}.json'
    if f.exists():
        return json.loads(f.read_text())['decision'] == 'RUN'
    if not p2_done(eps):
        return False
    lrs = sorted({j[3] for j in P2 if j[2] == eps} | {1e-5})
    val, test = {}, {}
    for arm in ('Real', 'Mixed'):
        for lr in lrs:
            dirs = [STORED_S2(arm, eps, s) if lr == 1e-5 else RUNS / rid(arm, eps, lr, s) for s in SEEDS]
            val[(arm, lr)] = float(np.mean([val_at_selected(d) for d in dirs])); test[(arm, lr)] = [test_auroc(d) for d in dirs]
    best = {a: max(lrs, key=lambda lr: val[(a, lr)]) for a in ('Real', 'Mixed')}
    res = {}
    for ds in ('cbis_ddsm', 'bcdr'):
        d = [test[('Mixed', best['Mixed'])][i][ds] - test[('Real', best['Real'])][i][ds] for i in range(3)]
        res[ds] = {'per_seed_test_auroc_diff': d, 'mean': float(np.mean(d)), 'n_pos': int(sum(x > 0 for x in d))}
    run = any(r['mean'] > 0 and r['n_pos'] >= 2 for r in res.values())
    out = {'eps': eps, 'rule': 'best lr per arm by seed-mean validation benign AUPRC (selected ckpt); RUN if on CBIS-DDSM or BCDR the '
           'seed-mean Mixed-Real test AUROC > 0 and >= 2/3 seeds > 0', 'val_means': {f'{a}@{LRTAG[lr]}': v for (a, lr), v in val.items()},
           'best_lr': {a: LRTAG[lr] for a, lr in best.items()}, 'mixed_minus_real_at_best_lr': res,
           'decision': 'RUN' if run else 'NOT RUN (no gain to explain)', 'decided_at': datetime.datetime.now().isoformat()}
    json.dump(out, open(f, 'w'), indent=1); log(f'P2b decision eps{eps}: {out["decision"]} {res}')
    return run


def jobs():
    J = list(GATES) + P2
    for e in (1, 60):
        if p2b_decision(e):
            J += P2B(e)
    return J + P3 + P4


def gate_ok():
    ok = True
    for _, a, e, lr, s in GATES:
        f = RUNS / rid(a, e, lr, s) / 'GATE_REPRODUCTION_CHECK.json'
        ok &= f.exists() and json.loads(f.read_text()).get('REPRODUCES') is True
    return ok


def requirement_met(j):
    if j[1] == 'SynPreDPFT':   # the fine-tune starts from the same-seed, same-lr SynOnlyNP run
        return done(('P4', 'SynOnlyNP', 'none', j[3], j[4]))
    return True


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
_A.add_argument('--wait_pid', type=int, default=None, help='start only after this pid (the Task-6 launcher of this lane) has exited')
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
    ref = STORED_S2(arm, eps, 42); mx = 0.0
    for ds in ('cbis_ddsm', 'bcdr'):
        a, b = load_swin_preds(out, ds), load_swin_preds(ref, ds)
        assert sorted(a) == sorted(b)
        mx = max(mx, max(abs(a[k][1] - b[k][1]) for k in a))
    e_new = json.load(open(out / 'training_results.json'))['epsilon']; e_old = json.load(open(Path(ref) / 'training_results.json'))['epsilon']
    sel_new = json.load(open(out / 'test_metrics.json'))['epoch']; sel_old = json.load(open(Path(ref) / 'test_metrics.json'))['epoch']
    ok = mx == 0.0 and e_new == e_old and sel_new == sel_old
    res = {'arm': arm, 'eps': eps, 'reference': ref, 'max_abs_prob_diff': mx, 'eps_history_identical': e_new == e_old,
           'selected_epoch_new_old': [sel_new, sel_old], 'REPRODUCES': ok}
    json.dump(res, open(out / 'GATE_REPRODUCTION_CHECK.json', 'w'), indent=1)
    log(f'GATE {arm} eps{eps} s42: {res}')
    return ok


def dry_run():
    J = jobs(); print(f'{len(J)} jobs (P2b appended only after its decision):')
    for j in J:
        block, arm, eps, lr, seed = j; data, bs, dp = ARMS[arm]
        extra = ['--pretrained_checkpoint', str(RUNS / rid('SynOnlyNP', 'none', lr, seed) / 'best_model.pth'), '--finetune_head_strategy', 'keep'] if arm == 'SynPreDPFT' else []
        cmd = ['--seed', str(seed), '--learning_rate', '0.00001', *data, '--batch_size', str(bs), *((DPF + ['--epsilon', str(eps)]) if dp else []), *extra] + \
              (['--lr_override', f'{lr:g}'] if lr != 1e-5 else [])
        print(f'{block:4s} {rid(arm, eps, lr, seed):38s} ' + ' '.join(cmd).replace('$MDP_DATA/', '$D/').replace(PD, '$PD'))
    for e in (1, 60):
        print(f'P2b eps{e} (conditional, 9 jobs):', [rid(*j[1:]) for j in P2B(e)][:3], '...')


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
    log(f'launcher start pid={os.getpid()} lane={LANE.lane} sticky GPU {STICKY[0]} (lr-tuning extension, claims)')
    tried = set()
    while True:
        J = jobs()
        pending = [j for j in J if repr(j) not in tried and not done(j)]
        if not pending:
            unfinished = [j for j in J if not done(j)]
            if any(claim_alive(repr(j)) for j in unfinished) or (unfinished and not all(p2_done(e) for e in (1, 60)) and
                                                              any(claim_alive(repr(j)) for j in P2)):
                time.sleep(120); continue   # other lane still running a job (P2b decisions wait for P2)
            if unfinished:
                log(f'queue exhausted with {len(unfinished)} unfinished job(s) (failed/aborted): {[rid(*j[1:]) for j in unfinished][:10]}')
            break
        runnable = [j for j in pending if requirement_met(j) and (j in GATES or gate_ok())]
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
        block, arm, eps, lr, seed = j
        out, ok = run_job(block, arm, eps, lr, seed, g)
        if j in GATES:
            if not ok or not gate_check(out, arm, eps):
                STOP.touch(); log('GATE FAILED: reproduction mismatch -> STOP written, nothing further runs'); return
    log('ALL DONE (queue empty)')


if __name__ == '__main__':
    main()
