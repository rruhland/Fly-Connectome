import numpy as np

from scripts.continual import motion_search_score as score, contact_location as location


def test_reconstruct_adaptive_and_random_motion():
    rows, _ = score.read(set())
    limits = score.job.engine.motor.Motor(False).limits
    for r in rows:
        for role in score.ROLES:
            batch = location.restore(r, role, limits)
            assert abs(batch).max() <= .8
            np.testing.assert_array_equal(batch[:, :r['lead']],
                                          np.repeat(batch[:1, :r['lead']], len(batch), axis=0))
            if role.startswith('wait'):
                assert not batch[:, :r['lead']].any()
    result = score.load(score.ROOT/'results.json', set())
    for k, v in score.grade(rows).items():
        assert result[k] == v
    assert result['timing'] and not any(result['feedback'].values())


def test_projection_and_matching():
    rows, _ = score.read(set())
    records = [r for i in range(4) for r in location.load(location.ROOT/f'case-{i}.json.gz', set())['rows']]
    assert len(records) == 19
    for r, x in zip(rows, sorted(records, key=lambda x: x['game']), strict=True):
        assert (r['id'], r['leg']) == (x['id'], x['leg'])
        d = r['scores']['pace']
        assert [t['i'] for t in x['touches']] == np.flatnonzero(d['hit']).tolist()
        for t in x['touches']:
            assert t['legal'] == d['legal'][t['i']]
            delta = np.subtract(t['before'][:3], t['approach'][4:7])
            radius = np.linalg.norm(np.cross(delta, t['approach'][7:10]))
            np.testing.assert_allclose(radius, t['radius'], atol=1.e-12)
    result = location.load(location.ROOT/'results.json', set())
    for k, v in location.grade(records).items():
        assert result[k] == v
