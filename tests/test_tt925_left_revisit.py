from pathlib import Path
from scripts.experimental import tt925_left_revisit as G, tt927_left_exact as A
from scripts.experimental.tt4_transfer_trial import _read,_hash


def check(m):
    p = _read(m.PLAN)
    assert all(_hash(Path(f)) == v for f,v in p['pins'].items())
    s = _read(m.ROOT/'summary.json')
    assert s['protocol'] == _hash(m.PLAN)
    return p,s


def test_course():
    p,s = check(G)
    assert p['start'] == _read(G.D.LAST)['end']
    state = p['start']
    total = 0
    for i,(c,h) in enumerate(zip(p['cases'],s['files'],strict=True)):
        f = G.path(i)
        g = _read(f)
        assert h == _hash(f) and g['protocol'] == s['protocol'] and g['start'] == state
        pt = g['point']
        assert c == dict(card=pt['card'],shot=pt['shot'])
        assert all(q['portfolio'][0]['sector']=='left' for q in pt['placements']['requested'][1:])
        state = g['end']
        total += pt['closing_count']
    assert len(state['lessons'])-len(p['start']['lessons']) == s['left'] == 36
    assert s['advance'] and s['won'] == 24 and s['wing'] == 5
    assert total == s['practice']['legal'] == s['practice']['answered'] == 58


def test_identical_receipts():
    p = _read(A.PLAN)
    assert all(_hash(Path(f)) == v for f,v in p['pins'].items())
    s = _read(A.ROOT/'summary.json')
    z = _read(A.ROOT/'matched.json')
    assert z['protocol'] == _hash(A.PLAN) and z['table'] == _hash(A.ROOT/'summary.json')
    assert s['protocol'] == _hash(A.R.PLAN)
    assert all(_hash(Path(f)) == v for f,v in s['files'].items())
    assert len(z['removed']) == 1 and z['matched'] == 35
    stats = A.R.evaluate(s['rows'])
    assert stats['capacity'] == 29
    excluded = set()
    i = 0
    for group in p['jobs']:
        q = _read(A.path(group[0]['parent']))
        for c,r in zip(group,q['rows'],strict=True):
            assert r['case'] == s['rows'][i]['case'] == c
            for wing,item in enumerate(r['records']):
                a = item['replay']
                assert a['commands'] == A.R.digest_json(item['tape'])
                assert a['legal'] == s['rows'][i]['legal'][wing]
                if a.get('arrival',c['arrival'])!=c['arrival']:
                    assert wing!=s['rows'][i]['route']['use']
                    excluded.add(i)
            i += 1
    assert excluded == {v['index'] for v in z['removed']} == {21}
    for k,v in stats['results'].items():
        paid = [b for j,(a,b) in enumerate(v['outcomes']) if j not in excluded]
        assert sum(paid) == z['stats'][k]['total']
    assert not any(z[t] for t in ('transfer','online','both'))
