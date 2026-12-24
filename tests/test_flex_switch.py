import json

from scripts.continual import flex_switch_score as flex, delivered_pitch as angles, drive_cross as motor
from scripts.continual.flight_lessons_score import load


def test_paired_flex_response():
    old = json.loads((flex.prior.ROOT/'results.json').read_text())
    new = load(flex.ROOT/'results.json', set())
    pairs = flex.paired(old['groups'], new['groups'])
    assert pairs == new['pairs']
    assert flex.summary(pairs) == new['interaction']
    assert new['interaction']['order'] == [4, 13]
    assert new['interaction']['supported']
    for k in flex.ROLES:
        assert len(new['waits'][k]) == 4
        assert not any(r['allowed'] or r['wrote'] for r in new['waits'][k])


def test_paired_motor_response():
    old = json.loads((flex.prior.ROOT/'results.json').read_text())
    new = load(motor.ROOT/'results.json', set())
    effects = motor.effects(old['groups'], new['groups'])
    assert effects == new['interaction']
    assert effects['splits'] == [1, 27] and effects['passed']
    assert sum(abs(r['standard']['broad']-r['alternate']['broad']) for r in effects['rows']) == 2


def test_optical_records_and_chronology():
    saved = load(angles.ROOT/'results.json', set())
    for key, root in [('previous', flex.prior.ROOT), ('swapped', flex.ROOT)]:
        rows = []
        for g in range(4):
            for r in flex.job.sim.play.read(root/f'part-{g}.json.gz'):
                if r['level'] is not None and r['role'] in flex.ROLES:
                    # Scoring-only world data and measured unquantized angles are unavailable.
                    tr = [{k: t[k] for k in ('effect', 'encoder', 'obs', 'readout', 'started', 'stopped')}
                          for t in r['trace']]
                    row = angles.evidence(tr, r['prefix']['origin'])
                    for m in row['records']:
                        assert m['read'] < m['available'] < m['first']
                    rows.append(dict(row, seed=r['seed'], role=r['role'], group=g))
        assert angles.evaluate(rows) == saved[key]
        assert saved[key]['overall']['passed']
