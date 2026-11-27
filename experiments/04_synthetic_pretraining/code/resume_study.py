# As executed for the paper; only absolute server paths were replaced by $MDP_* placeholders
# (see experiments/README.md). Executed sha256: 89b0ad31395405ba113f7d80a8f967be47aa75a7856c5df69b4f3a44d6b42e87
"""Resume the frozen study, retaining interrupted artifacts and passed gates."""
import fcntl
import json
import traceback
from pathlib import Path
import run_study as study


def main():
    lock = (study.ROOT / 'logs/resume.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    study.STATUS.update(json.loads((study.ROOT / 'STATUS.json').read_text()))
    assert not (study.ROOT / 'decisions/ALL_DECISIONS_LOCKED.json').exists()
    for gate in study.PLAN['gates']:
        result = json.loads((study.ROOT / 'checks' / f"GATE_{gate['backbone']}.json").read_text())
        assert result['PASS'] and result['max_abs_prediction_difference'] == 0
        assert (Path(gate['output']) / 'TRAIN_COMPLETE.json').exists()
    # Preserve partial attempts; restart their full accounting/training schedule.
    for job in study.PLAN['new']:
        output = Path(job['output'])
        if output.exists() and not (output / 'TRAIN_COMPLETE.json').exists():
            archive = study.ROOT / 'interrupted' / (output.name + '_' + study.time.strftime('%Y%m%d_%H%M%S'))
            archive.parent.mkdir(exist_ok=True)
            output.rename(archive)
            study.save(archive / 'INTERRUPTION.json', {'archived': study.now(), 'reason': 'Processes disappeared without recorded exception; exact cause unknown', 'restart': 'Full run from original seed; partial attempt is not a replicate'})
            study.status(job, 'RESTART_PENDING', interrupted_output=str(archive))
            study.log('PRESERVED_INTERRUPTED ' + str(archive))
    def passed_gate(job):
        study.log('REUSE_VERIFIED_GATE ' + job['backbone'])
        return True
    study.gate = passed_gate
    study.log('RESUME: reuse complete runs and verified gates; restart partial runs')
    try:
        study.main()
    except BaseException as error:
        study.save(study.ROOT / 'RESUME_FAILURE.json', {'error': str(error), 'traceback': traceback.format_exc(), 'time': study.now()})
        raise


if __name__ == '__main__':
    main()
