import numpy as np

from scripts.continual import track_teacher as track


def test_window_and_actual_contact_are_separate():
    row = dict(cost=list(range(64)), legal=[[True]*64]*3, y=[[-1.41]*64]*3)
    d = track.grade([row])
    assert d['early']['stable'] == [1, 1]
    assert d['early']['intended'] == [0, 0]
    assert d['usual']['intended'] == [1, 1]


def test_rebuild_all_track_teacher_movements():
    from scripts.experimental import tt1065_rotary_transfer as body
    d = track.load(track.ROOT/'results.json', set())
    cap = np.array(track.load(track.job.effect_practice.flight.ROOT/'results.json', set())['cap'])
    arm, shift = body.Arm(), track.engine.load_shift()
    limits = track.engine.motor.Motor(False).limits
    for r in d['rows']:
        s, ref = np.array(r['samples']), np.array(r['ref'])
        assert np.all(s[:32, 2] > -1.30) and np.all(s[32:, 2] <= -1.30)
        code, cost = track.solve(arm, shift, s, ref, cap, limits)
        np.testing.assert_allclose(code, r['code'])
        np.testing.assert_allclose(cost, r['cost'])
        batch = track.tapes(code, r['lead'], ref, limits)
        assert track.job.prior.stamp(batch) == r['stamp']
        assert np.all(~np.array(r['legal']) | np.isfinite(np.array(r['y'], float)))
    assert len(d['rows']) == 7
    for k, v in track.grade(d['rows']).items():
        assert d[k] == v
