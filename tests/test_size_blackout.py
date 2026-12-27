import pytest
from scripts.continual import size_blackout as m, size_blackout_score as s


def test_only_the_successor_of_the_first_oversize_is_removed():
    w = m.Width()
    obs = [False, True, True, False, True, False]
    assert [w.advance(q) for q in obs]==[False,False,True,False,False,False]


def test_a_missing_reference_or_center_does_not_start_a_velocity():
    def seen(i):
        return dict(stamp=i*.032,read=i*.032+.025,reject=0<i<3,accepted=not 0<i<3)

    seq = list(map(seen,range(5)))
    assert s.window(seq[1:]) is None
    assert s.window(seq[:3])['available'] is False
    assert s.window(seq[:4])['velocity'] is None
    full = s.window(seq)
    assert full['margin']==pytest.approx(-.001)
    assert full['velocity']==pytest.approx(.153)


def test_affected_only_and_no_displaced_activations():
    d = s.pair.read(m.ROOT/'results.json.gz')
    rows = [r for r in d['rows'] if 'proof' in r]
    assert [(r['panel'],r['i']) for r in rows]==m.roster()
    assert all(r['change']['start']['start']==r['change']['end']['start'] for r in rows)
    assert all(r['double']==r['strict'] for r in d['rows'] if 'proof' not in r)
    assert s.total(rows,'double')==d['stats']['affected']['double']
    assert s.total(d['rows'],'double')['measured']['unavailable']==1
    assert s.physical()[0]==d['real']
