"""Audit delay comparisons on actual fresh games, including each common opening."""
from . import tt388_direct_report as opening, tt389_actuator_delay as study
from .tt4_transfer_trial import _read, _write


def report():
    results = {}
    for role in ('assisted', 'pupil', 'corrected'):
        nominal = (study.study.ROOT / 'held-baseline-mixed.json.gz' if role == 'assisted'
                   else study.ROOT / f'held-{role}-lag0.json.gz')
        delayed = study.ROOT / f'held-{role}-lag2.json.gz'
        pair = opening.compare(nominal, delayed)
        rows = _read(delayed)['rows']
        if any(not r['tt389']['changed'] or abs(r['tt389']['delay_s']-2/60) > 1e-8 for r in rows):
            raise ValueError('A physical game did not actually exercise the delay')
        if role != 'assisted' and (pair['teacher']['near_searches'] or pair['pupil']['near_searches']):
            raise ValueError('Unexpected near planner in search-free trials')
        results[role] = dict(nominal=pair['teacher'], delayed=pair['pupil'], common_openings=[
            dict(id=q['id'], same_flight=q.get('identical_incoming'), nominal=q.get('teacher'), delayed=q.get('pupil'))
            for q in pair['openings']])
    _write(study.ROOT / 'comparison.json', results)


if __name__ == '__main__':
    report()
