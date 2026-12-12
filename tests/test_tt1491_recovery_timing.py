from pathlib import Path

import numpy as np

from scripts.experimental import tt1491_recovery_timing as A
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_bounded_redistribution():
    u = np.zeros((40,5))
    u[:6,0], u[:6,3] = .65,-.65
    u[6:12,0], u[6:12,3] = -.75,.75
    t = A.tapes(u)
    np.testing.assert_allclose(t[5,:6,0],.70)
    np.testing.assert_allclose(t[5,:6,3],-.70)
    np.testing.assert_allclose(t[6,:6,0],.30)
    np.testing.assert_array_equal(t[0],u)
    np.testing.assert_array_equal(t[:,12:],0.)
    np.testing.assert_array_equal(t[:,:,[1,2,4]],0.)
    np.testing.assert_allclose((t[:,:12]-u[:12]).sum(1),0.,atol=1.e-12)


def test_all_replies_and_gap_response():
    n = _read(A.N.ROOT/'summary.json')
    assert all(_hash(Path(f))==v for f,v in n['pins'].items())
    with np.load(A.N.DATA) as d:
        assert len(d['state'])==len(d['received'])==14
    assert [r['prefix'] for pt,g in A.N.jobs() for r in g]==[r['prefix'] for r in n['rows']]
    assert _read(A.PLAN)==A.design()
    s = _read(A.ROOT/'summary.json')
    assert s['protocol']==_hash(A.PLAN)
    seen = set()
    for label,src,counts,expected in [
        ('tt1430',_read(A.D.ROOT/'summary.json'),[46,41,35,44,45,41,35],[36,29,27]),
        ('tt1451',n,[6,4,7,6,6,4,6],[5,5,6])]:
        group = s['groups'][label]
        assert group['stats']==A.summarize(group['rows'])
        assert group['stats']['all']['legal']==counts
        high = changed = low_moved = 0
        for r,b in zip(group['rows'],src['rows'],strict=True):
            assert r['prefix']==b['prefix'] and r['prefix'] not in seen
            seen.add(r['prefix'])
            assert r['legal'][0]==b['paid'] and r['touch'][0]==b['touched']
            pt = A.D.read(Path(b['f']))['points'][b['point']]
            w = pt['windows'][r['leg']]
            np.testing.assert_array_equal(r['lag'],np.subtract(w['ticks'][0]['ref'],w['ticks'][0]['q'])[:5])
            if abs(r['lag'][0])>=.1:
                high += 1
                assert r['pan_shift'][1]==0.
                t = w['t']
                d = A.tapes(np.array(pt['actions'][t-6:t+6])[:,:5])
                changed += int(np.max(abs(d[1,:6,0]-d[0,:6,0]))>1.e-8)
            else:
                low_moved += int(abs(r['pan_shift'][1])>.001)
        assert [high,changed,low_moved]==expected
