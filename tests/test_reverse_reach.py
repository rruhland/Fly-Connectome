import numpy as np
from scripts.continual import reverse_score as score
from scripts.continual.reverse_score import job, ROOT, load


def test_candidates_decode_and_reproduce_the_recorded_controls():
    limits = job.engine.motor.Motor(False).limits
    result = load(ROOT/'results.json', set())
    rows = []
    for i in range(4):
        data = load(ROOT/f'case-{i}.json.gz', set())
        assert result['cap'] == data['cap']
        original = load(job.states.ROOT/f'case-{i}.json.gz', set())
        index = {(r['id'], r['leg']): r for r in original['rows']}
        for r in data['rows']:
            b = index[r['id'], r['leg']]
            assert r['f'] == b['f'] and b['length'] > 4 and r['offset'] > .055
            assert [x[-1] for x in r['original']['wins']] == [x[0] for x in b['wins']]
            for name in ('original', 'mixed'):
                v = r[name]
                assert v['choice'] == np.argmin([a['cost'] for a in v['fitted']])
                codes = [a['code'] for a in v['fitted']]
                if name == 'original':
                    codes.append(b['code'])
                tape = np.stack([job.memory.decode(np.array(c), 60*r['f'][2], np.array(v['ref']), limits)
                                 for c in codes])
                assert job.study.prior.stamp(tape) == v['stamp']
        rows.extend(data['rows'])
    assert len({(r['id'], r['leg']) for r in rows}) == len(rows) == 66
    for name in ('original', 'mixed'):
        assert score.evaluate(rows, name) == result['report']['all'][name]
        assert not result['report']['all'][name]['advance']


def test_disk_clearance_matches_scalar_grader():
    from scripts.continual import early_reach as early
    rng = np.random.default_rng(925)
    p = rng.uniform([-.4, -1.48, .70], [.4, -1.2, .88], (1000, 3))
    normal = rng.normal(size=p.shape)
    normal[:3] = np.eye(3)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    expected = [job.teach.geometry.sink(a, b) for a, b in zip(p, normal, strict=True)]
    np.testing.assert_allclose(early.sink(p, normal), expected, atol=1.e-12)


def test_timing_counts_only_new_feasible_approaches():
    from scripts.continual import early_reach as early, preparation_time as timing
    d = load(early.ROOT/'results.json', set())
    assert early.summarize(d['rows']) == d['report']
    index = {(r['id'], r['leg']): r for r in d['rows']}
    data = load(timing.ROOT/'results.json', set())
    assert timing.summarize(data['rows']) == data['report']
    for r in data['rows']:
        previous = index[r['id'], r['leg']]
        assert r['cue'] == dict(previous['wide'], lead=0)
        leads = [r[k]['lead'] for k in timing.EVENTS]
        assert sorted(leads) == leads and r['leg'] > 0
    assert sum(r['opened'] for r in data['rows']) == d['report']['opened']


def test_anticipation_stops_at_available_input_and_precedes_updates():
    from scripts.continual import early_motion as study

    def samples():
        yield [0., 1., 1., .2, -3., 1.], False
        raise AssertionError('future reading')
    assert study.read(samples(), 0)[0] == 0
    assert study.read([(None, False), (None, True)], 2) == (1, None)
    d = load(study.ROOT/'results.json.gz', set())
    for v in d['result'].values():
        history = []
        for r in v['rows']:
            x = None if r['key'] is None else np.array(r['key'])
            np.testing.assert_allclose(study.predict(history, x), r['pred']['carry'], atol=1.e-12)
            if x is not None:
                history.append((x, np.array(r['rate'])))
        assert study.grade(v['rows']) == v['report']
        assert v['report']['advance'] and v['report']['transfer']
