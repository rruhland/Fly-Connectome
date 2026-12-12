from pathlib import Path
from scripts.experimental import tt884_handoff_survival as H
from scripts.experimental.tt4_transfer_trial import _read, _hash
from scripts.experimental.tt19_view_full_game import digest_json

B = H.B


def test_once_repair():
    a = H.check()
    assert all(_hash(Path(f)) == h for f, h in _read(B.PLAN)['pins'].items())
    assert len(a['files']) == 14
    hits, openings = [], []
    for i, r in enumerate(B.material()):
        z = _read(B.path(i))
        assert z['protocol'] == _hash(B.PLAN) and z['case'] == r['case']
        assert z['history'][:15] == r['history'][:15]
        assert digest_json(z['tape']) == z['replay']['commands']
        if z['replay']['legal']:
            hits.append(i)
            if r['first']:
                openings.append(i)
    assert hits == a['hits'] and len(hits) == 11
    assert openings == a['openings'] == [6, 12]


def test_once_survival():
    a = H.check()
    s = _read(H.ROOT/'summary.json')
    assert s['protocol'] == _hash(H.PLAN)
    assert s['repairs'] == _hash(B.ROOT/'repairs.json')
    assert [r['i'] for r in s['rows']] == a['hits']
    for r in s['rows']:
        i = r['i']
        assert _hash(H.path(i)) == r['file']
        z, lesson = _read(H.path(i)), _read(B.path(i))
        assert z['protocol'] == s['protocol'] and z['lesson'] == a['files'][i]
        p = z['points'][0]
        src = _read(Path(lesson['case']['origin']))
        old = src['points'][-1]
        t, hand = lesson['onset'], p['hand']
        assert p['actions'][:t] == old['actions'][:t]
        assert p['actions'][t:hand] == lesson['tape'] + [[0.] * 6] * (hand-t-len(lesson['tape']))
        assert digest_json([e for e in p['events'] if e['step'] <= hand]) == lesson['replay']['events']
        assert p['credit'][lesson['case']['leg']]['eligibility'] is None
        count, state = old['opening_count'], p['start']
        assert digest_json(state) == old['windows'][0]['memory']
        for pt in z['points']:
            assert pt['opening_count'] == count and pt['start'] == state
            tally = H.S.match.PointCounter(count)
            tally.observe(pt['events'])
            count, state = tally.count, pt['end']
            assert pt['closing_count'] == count
            assert pt['reason'] == ('reached' if count == 30 else tally.finish()['reason'])
        assert count == r['after'] == src['returns']+1+r['follow']
        assert r['before'] == src['returns'] and z['end'] == state
    assert sum(r['after'] == 30 for r in s['rows']) == s['reached'] == 8


def test_rolling_contrast():
    import numpy as np
    from scripts.experimental import tt885_repair_contrast as K
    s = _read(K.ROOT/'summary.json')
    assert s['protocol'] == _hash(K.PLAN)
    assert all(_hash(Path(f)) == h for f, h in _read(K.PLAN)['pins'].items())
    assert (s['wins'], len(s['lessons']), s['faults'], s['n']) == (943, 10, 11, 699)
    assert sum(not r['paid'] for r in s['rows']) == s['exposed'] == 1
    assert all(max(r['w']) > 0 for r in s['rows'])
    assert len(s['rows']) == 20 and not s['advance']
    q = np.ones((2, 6))
    wins = np.zeros((1, 2, 6))
    losses = np.array([q, q[::-1]+1])
    q[0] = 0
    _, weights = K.lookup(wins, losses, q)
    np.testing.assert_allclose(weights, [0., .5])
