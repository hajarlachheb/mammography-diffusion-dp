# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: c89f71c35f98eb59244de55d6666563285d52a38dbc17806ec1ea0764439591f
"""User-requested Swin SynPre+RealFT scope; no other training routes."""
import csv
import fcntl
import json
import statistics
import traceback
from pathlib import Path
import run_study as s


def main():
    lock = (s.ROOT / 'logs/resume.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    s.STATUS.update(json.loads((s.ROOT / 'STATUS.json').read_text()))
    new = [j for j in s.PLAN['new'] if j['backbone'] == 'swin' and j['route'] == 'SynPre']
    reuse = [j for j in s.PLAN['reuse'] if j['backbone'] == 'swin' and j['route'] == 'SynPre']
    scope = s.ROOT / 'swin_synpre_only'
    scope.mkdir(exist_ok=True)
    s.save(scope / 'SCOPE.json', {'requested': s.now(), 'new_jobs': [j['id'] for j in new], 'reused_jobs': [j['id'] for j in reuse], 'other_training': 'cancelled by user; artifacts retained'})
    for j in s.PLAN['new']:
        if j not in new and not (Path(j['output']) / 'TRAIN_COMPLETE.json').exists():
            s.status(j, 'CANCELLED_BY_USER_SCOPE', output=j['output'])
    assert json.loads((s.ROOT / 'checks/GATE_swin.json').read_text())['PASS']
    s.preflight()
    s.log('SCOPE: Swin-T SynPre+RealFT only; 12 new runs, epsilon1/60, two LRs, three seeds')
    for j in new:
        if not s.safe_train(j):
            raise RuntimeError('Training failed: ' + j['id'])
    decisions = []
    for eps in [1, 6, 60]:
        jobs = [j for j in new + reuse if j['epsilon'] == eps]
        scores = {lr: [s.metadata(j)['val'] for j in jobs if j['lr'] == lr] for lr in [1e-5, 1e-3]}
        assert all(len(v) == 3 for v in scores.values())
        means = {lr: statistics.mean(v) for lr, v in scores.items()}
        decisions.append({'epsilon': eps, 'validation_means': means, 'selected_lr': max(sorted(means), key=means.get)})
    decision_path = scope / 'DECISIONS_LOCKED.json'
    s.save(decision_path, {'created': s.now(), 'test_results_used': False, 'decisions': decisions}, exclusive=True)
    for j in new:
        s.evaluate_swin(j)
        s.save(Path(j['output']) / 'EVAL_COMPLETE.json', {'time': s.now(), 'decision_locked_before_evaluation': True, 'decision_lock': str(decision_path), 'decision_lock_sha256': s.sha(decision_path)}, exclusive=True)
        s.status(j, 'EVALUATED', output=j['output'])
    rows = []
    for decision in decisions:
        jobs = [j for j in new + reuse if j['epsilon'] == decision['epsilon'] and j['lr'] == decision['selected_lr']]
        row = {'epsilon': decision['epsilon'], 'lr': decision['selected_lr'], 'n_seeds': 3}
        for ds in ['cbis_ddsm', 'bcdr']:
            for metric in ['auc_roc', 'auc_prc']:
                values = [json.loads((Path(j['output']) / 'test_metrics.json').read_text())['datasets'][ds]['malignant'][metric] for j in jobs]
                row[ds + '_' + metric + '_mean'] = statistics.mean(values)
                row[ds + '_' + metric + '_sample_sd'] = statistics.stdev(values)
        rows.append(row)
    with (scope / 'TABLE_SWIN_SYNPRE.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    s.save(scope / 'FINISHED.json', {'time': s.now(), 'new_runs': len(new)})


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        s.save(s.ROOT / 'SWIN_SYNPRE_FAILURE.json', {'error': str(error), 'traceback': traceback.format_exc(), 'time': s.now()})
        raise
