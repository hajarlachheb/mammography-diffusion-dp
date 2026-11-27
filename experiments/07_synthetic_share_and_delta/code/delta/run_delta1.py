#!/usr/bin/env python3
# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: aa073fbbe45ead571440231695d6c6d19dad8b19a9705c2bfb266435d48f3d50
"""delta = 1 zero-noise boundary for the MIDL delta ablation (requested 2026-11-18).

Uses the ACCEPTED trainer and evaluator unchanged (sha256 verified against the delta-extension freeze).
Differences from the delta<1 command lines (Real / Mixed arms, eps-6 DP-SGD, lr 1e-3):
  --delta 1                        boundary label only (no calibration is performed)
  --noise_multiplier 0             existing trainer flag -> PrivacyEngine.make_private(noise_multiplier=0.0)
                                   (sigma = 0 is an explicit experimental choice, NOT derived from eps=6, delta=1)
  --dp_selection_min_epsilon_fraction 0 --dp_selection_max_epsilon_fraction inf
                                   existing trainer flags. With sigma=0 the RDP accountant returns eps=inf, so the
                                   accepted [4.5, 6.3] eps window would reject every epoch and fall back to the
                                   final epoch. Widening the window to [0, inf] disables the gate, i.e. selection by
                                   validation benign AUPRC over all 300 epochs (same rule as the non-private runs).
Everything else (Opacus per-example clipping C=1, Poisson sampling q=1/9 or 1/33, BatchMemoryManager, AdamW,
300 epochs, batch sizes, augmentation, seeds) is the same command as the delta<1 runs.
"""
import csv, datetime, fcntl, hashlib, json, math, os, subprocess, sys, time, traceback, warnings
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                     # analysis/midl_delta1_boundary
BASE = ROOT.parents[1]
EXT = BASE / 'analysis/midl_delta_extended_20261116'
RUNROOT = Path('$MDP_RESULTS/paper_final/delta1_boundary')
RUNS = RUNROOT / 'runs'; LOG = RUNROOT / 'launcher.log'; STOP = RUNROOT / 'STOP'
spec = importlib.util.spec_from_file_location('accepted', BASE / 'analysis/midl_delta_ablation_20261112/scripts/delta_gpu_launcher.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
PY = m.PY
SEEDS = (42, 43, 44); ARMS = ('Real', 'Mixed')
SPE = {'Real': 9, 'Mixed': 33}; NTRAIN = {'Real': 1104, 'Mixed': 4104}
BOUNDARY = ['--delta', '1', '--epsilon', '6', '--noise_multiplier', '0',
            '--dp_selection_min_epsilon_fraction', '0', '--dp_selection_max_epsilon_fraction', 'inf']


def log(msg):
    line = f'{datetime.datetime.now():%Y-%m-%dT%H:%M:%S} {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f: f.write(line + '\n')


def status(stage, **kw):
    obj = dict(stage=stage, time=datetime.datetime.now().isoformat(timespec='seconds'), pid=os.getpid(), **kw)
    tmp = RUNROOT / 'STATUS.json.tmp'; tmp.write_text(json.dumps(obj, indent=2)); tmp.replace(RUNROOT / 'STATUS.json')
    log('STATUS ' + json.dumps(obj))


def rid(arm, seed):
    return f'{arm}_delta1_sigma0_lr1e-3_seed{seed}'


def cmd_for(arm, seed, out):
    data, bs, _ = m.ARMS[arm]
    return [PY, m.TRAINER, '--experiment_id', rid(arm, seed), '--output_dir', str(out), '--seed', str(seed), *m.COMMON_NO_LR,
            '--learning_rate', '0.00001', *data, '--batch_size', str(bs), *m.DPF, *BOUNDARY, '--lr_override', '0.001']


def verify_sources():
    frozen = json.loads((EXT / 'SOURCE_HASHES.json').read_text())
    res = {}
    for p in (m.TRAINER, m.EVAL, str(BASE / 'analysis/midl_delta_ablation_20261112/scripts/delta_gpu_launcher.py')):
        h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        assert h == frozen[p], f'accepted source changed: {p}'
        res[p] = h
    data = json.loads((EXT / 'DATA_FREEZE.json').read_text())
    h = hashlib.sha256(Path(data['manifest_path']).read_bytes()).hexdigest()
    assert h == data['manifest_sha256'], 'data manifest changed'
    res[data['manifest_path']] = h
    res[__file__] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (ROOT / 'SOURCE_HASHES.json').write_text(json.dumps(res, indent=2))


def accountant_probe():
    """Record what Opacus does at delta=1 (nothing is modified)."""
    from opacus.accountants.utils import get_noise_multiplier
    from opacus.accountants import RDPAccountant
    rows = []
    for arm in ARMS:
        q = 1 / SPE[arm]; steps = 300 * SPE[arm]
        r = dict(arm=arm, q=q, steps=steps)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                s = get_noise_multiplier(target_epsilon=6, target_delta=1.0, sample_rate=q, epochs=300, accountant='rdp')
                a = RDPAccountant(); a.history = [(s, q, steps)]
                r.update(calibration_delta1='returned_without_error', calibrated_sigma_delta1_NOT_USED=s, eps_reported_at_that_sigma=a.get_epsilon(1.0))
            except Exception as e:
                r.update(calibration_delta1='raised', error=repr(e))
            r['warnings'] = sorted({str(x.message) for x in w})
        for s in (2.0, 5.0):
            a = RDPAccountant(); a.history = [(s, q, steps)]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); r[f'eps_delta1_at_sigma{s:g}'] = a.get_epsilon(1.0)
        a = RDPAccountant(); a.history = [(0.0, q, steps)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); r['eps_sigma0_delta1'] = a.get_epsilon(1.0)
        rows.append(r)
    (ROOT / 'ACCOUNTANT_PROBE.json').write_text(json.dumps(rows, indent=2, default=str))
    return rows


def pick_gpu():
    while True:
        if STOP.exists():
            raise RuntimeError('STOP file present')
        for i, g in sorted(m.gpu_state().items(), key=lambda kv: -kv[1]['free']):
            if g['free'] >= 12000 and not g['sisa']:
                return i
        time.sleep(60)


def check_run(arm, seed, out):
    import numpy as np, torch
    tr = json.loads((out / 'training_results.json').read_text()); a = tr['rc_args']; dp = tr['rc_dp_setup']
    tl = (out / 'train.log').read_text(errors='ignore')
    ck = torch.load(out / 'best_model.pth', map_location='cpu', weights_only=False)
    spe = SPE[arm]; gd = tr['grad_diag']
    sel = max(range(300), key=lambda i: (tr['val_auprc'][i], -tr['val_loss'][i]))
    c = {
        'lr_override_in_log': '[rc] lr_override: 1e-05 -> 0.001' in tl,
        'make_private_sigma0_in_log': 'DP attached via make_private (noise_multiplier=0.0, max_grad_norm=1.0)' in tl,
        'trainable_296066': 'Trainable parameters: 296,066' in tl,
        'rc_args_delta_1': a['delta'] == 1.0, 'rc_args_sigma_0': a['noise_multiplier'] == 0.0,
        'enable_dp': a['enable_dp'] and not a['no_dp'], 'lr': a['learning_rate'] == 1e-3,
        'adamw_wd': a['optimizer'] == 'adamw' and a['weight_decay'] == 1e-8,
        'opt_sigma_0': dp['noise_multiplier'] == 0.0, 'C_1': dp['max_grad_norm'] == 1.0,
        'q': abs(dp['sample_rate'] - 1 / spe) < 1e-12, 'steps_per_epoch': dp['steps_per_epoch'] == spe,
        'n_train': dp['n_train'] == NTRAIN[arm], 'epochs_300': len(tr['train_loss']) == 300,
        'updates': sum(g['logical_steps'] for g in gd) == 300 * spe,
        'noise_exactly_zero_all_epochs': all(g['noise_norm_mean'] == 0.0 for g in gd),
        'clipping_active': all(g['clip_fraction'] > 0 for g in gd),
        'eps_inf_all_epochs': all(math.isinf(e) for e in tr['epsilon']),
        'not_fallback': not ck.get('fallback_final_checkpoint', False),
        'selected_is_argmax_val_auprc_all_epochs': ck['epoch'] == sel,
        'ckpt_sigma0_delta1': ck['noise_multiplier'] == 0.0 and ck['delta'] == 1.0,
    }
    info = dict(selected_epoch_1based=ck['epoch'] + 1, updates=sum(g['logical_steps'] for g in gd),
                mean_logical_batch=float(np.mean([g['mean_logical_batch'] for g in gd])),
                clip_fraction_mean=float(np.mean([g['clip_fraction'] for g in gd])),
                clip_fraction_last=gd[-1]['clip_fraction'], sample_rate=dp['sample_rate'],
                expected_batch_size=dp['expected_batch_size_used'])
    res = dict(checks=c, ALL_OK=all(c.values()), **info)
    (out / 'BOUNDARY_CHECK.json').write_text(json.dumps(res, indent=1))
    return res


def run(arm, seed):
    out = RUNS / rid(arm, seed)
    if (out / 'test_metrics_final.json').exists() and (out / 'BOUNDARY_CHECK.json').exists():
        log(f'SKIP finished {out.name}'); return True
    if (out / 'best_model.pth').exists():
        raise RuntimeError(f'partial run exists, review before resuming: {out}')
    out.mkdir(parents=True, exist_ok=True)
    g = pick_gpu()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(g), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
    cmd = cmd_for(arm, seed, out)
    (out / 'job.json').write_text(json.dumps(dict(arm=arm, seed=seed, delta_label=1, sigma=0.0, privacy='zero-noise boundary, no meaningful DP guarantee',
                                                  lr=1e-3, gpu=g, gpu_uuid=subprocess.check_output(['nvidia-smi', f'--id={g}', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip(),
                                                  cmd=cmd, start=datetime.datetime.now().isoformat()), indent=1))
    status('TRAINING', run=out.name, gpu=g); t0 = time.time()
    with open(out / 'train.log', 'w') as f:
        r = subprocess.run(cmd, cwd=m.BASE, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not (out / 'training_results.json').exists():
        raise RuntimeError(f'training failed rc={r.returncode}: {out}')
    chk = check_run(arm, seed, out)
    if not chk['ALL_OK']:
        STOP.touch(); raise RuntimeError(f'boundary check failed {out}: {[k for k, v in chk["checks"].items() if not v]}')
    status('EVALUATING', run=out.name, gpu=g)
    # identical evaluation to the accepted launcher: selected checkpoint + final-epoch head
    import torch
    ev = [PY, m.EVAL, '--test_data_cbis', m.CBIS, '--test_data_bcdr', m.BCDR, '--model', 'swin_t', '--device', 'cuda', '--batch_size', '128',
          '--normalize_05', '--positive_class', 'both', '--save_predictions']
    r1 = subprocess.run(ev + ['--checkpoint', str(out / 'best_model.pth'), '--output_file', str(out / 'test_metrics.json')], cwd=m.BASE, env=env,
                        stdout=open(out / 'eval.log', 'w'), stderr=subprocess.STDOUT)
    base = torch.load(out / 'best_model.pth', map_location='cpu', weights_only=False)
    h = torch.load(out / 'rc_head_final.pt', map_location='cpu', weights_only=False)
    ck = dict(base); sd = dict(base['model_state_dict'])
    for k, v in h['head_state_dict'].items():
        assert k in sd and sd[k].shape == v.shape, k
        sd[k] = v
    ck['model_state_dict'] = sd; ck['epoch'] = h['epoch']; ck['epsilon'] = h.get('epsilon'); ck['rc_criterion'] = 'final'
    fdir = out / 'final_epoch'; fdir.mkdir(exist_ok=True); tmp = fdir / 'tmp_final_full.pth'; torch.save(ck, tmp)
    r2 = subprocess.run(ev + ['--checkpoint', str(tmp), '--output_file', str(fdir / 'test_metrics.json')], cwd=m.BASE, env=env,
                        stdout=open(fdir / 'eval.log', 'w'), stderr=subprocess.STDOUT)
    tmp.unlink()
    if r1.returncode != 0 or r2.returncode != 0:
        raise RuntimeError(f'evaluation failed {out}: best rc={r1.returncode} final rc={r2.returncode}')
    os.replace(fdir / 'test_metrics.json', out / 'test_metrics_final.json')
    log(f'done {out.name} train+eval {time.time() - t0:.0f}s selected_epoch={chk["selected_epoch_1based"]} updates={chk["updates"]}')
    return True


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = (RUNROOT / 'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_sources(); accountant_probe()
    if '--dry_run' in sys.argv:
        for s in SEEDS:
            for a in ARMS: print(' '.join(cmd_for(a, s, RUNS / rid(a, s))))
        return
    for s in SEEDS:
        for a in ARMS:
            run(a, s)
    status('COMPLETE', runs=6)


if __name__ == '__main__':
    try:
        main()
    except BaseException as e:
        status('FAILED', error=str(e), traceback=traceback.format_exc()); raise
