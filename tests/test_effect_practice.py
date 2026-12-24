import numpy as np

from scripts.continual import effect_practice_score as check


def test_rebuild_motion_batches_and_payoffs():
    from scripts.experimental import tt1065_rotary_transfer as body
    rows, _ = check.read(set())
    arm, shift = body.Arm(), check.job.engine.load_shift()
    limits = check.job.engine.motor.Motor(False).limits
    for r in rows:
        d, batch = check.learner.tapes(arm, shift, np.array(r['ref']), np.array(r['code']),
                                       np.array(r['f']), limits)
        assert d == r['offset'] and check.job.study.prior.stamp(batch) == r['stamp']
        assert batch.shape == (97, 46, 5) and abs(batch).max() <= .8
    assert [sum(any(r[k]) for r in rows if not r['legal'][0])
            for k in ('hit', 'legal', 'stable')] == [23, 5, 2]
    result = check.load(check.ROOT/'results.json', set())
    for k, v in check.grade(rows).items():
        assert v == result[k]
    assert not result['passed'] and result['scores']['carry']['changes'] == 0


def test_first_choice_does_not_read_own_outcomes():
    rows, _ = check.read(set())
    train = [r for r in rows if r['game'] < 24]
    first = next(r for r in rows if r['game'] >= 24)
    public = {k: first[k] for k in ('f', 'offset')}
    assert check.decide(train, [public]) == check.decide(train, [first])
