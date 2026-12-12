from pathlib import Path
import sys
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2190_speed_envelope as S, tt2194_rim_audit as A
from scripts.experimental.tt4_transfer_trial import _hash,_read
sys.setrecursionlimit(limit)

T = A.T
Z,H = T.Z,T.Z.H


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_speed_screen():
    check(_read(S.PLAN))
    s = S.report()
    assert s==_read(S.ROOT/'summary.json')
    for key,n in [('geometry',49),('early',45),('late',45),('speed',30),('ramp',26)]:
        assert sum(row['65_'+key] for row in s['stats'].values())==n


def test_substep_trace():
    check(_read(H.PLAN))
    s = H.report()
    check(s)
    assert s==_read(H.ROOT/'summary.json')
    assert s['groups']['selected']['inward']==14
    assert s['groups']['cross']['won']==127
    assert s['groups']['stay']['won']==84


def test_timing_window():
    check(_read(Z.PLAN))
    s = Z.report()
    check(s)
    assert s==_read(Z.ROOT/'summary.json') and not s['passed']
    assert s['stats']['held']['covered']==9
    d = Z.load()
    with np.load(T.BANK) as f,np.load(T.C.K.G.LIMITS) as lim,np.load(Z.SRC) as src:
        bank,limits = dict(f),lim['limits']
        idx = np.argmax(d['legal'][:31].sum(0))
        assert idx==bank['option']==28 and d['legal'][31:,idx].sum()==5
        np.testing.assert_array_equal(bank['shift'],Z.grid()[idx])
        sources = [T.R.B.C.ROOT/str(i)/'summary.json' for i in range(4)]
        sources.append(T.R.B.Z.ROOT/'summary.json')
        i = 0
        for path in sources:
            for r in _read(path)['rows']:
                w = _read(Path(r['f']))['points'][r['point']]['windows'][r['leg']]
                if not T.R.B.C.alert(w):
                    continue
                t = w['ticks'][0]
                base = T.gesture(t,limits,bank,2)
                new = T.gesture(t,limits,bank,1)
                np.testing.assert_allclose(base,src['moves'][i,1],atol=1.e-12)
                np.testing.assert_array_equal(new[:Z.J],base[:Z.J])
                expected = Z.move(t,limits,d['q'][i],d['eta'][i],d['z'][i],*Z.grid().T)
                np.testing.assert_allclose(new,expected[idx],atol=1.e-12)
                assert abs(new).max()<=.8
                i += 1
        assert i==49


def test_native_comparison():
    for mode in T.MODES:
        check(_read(T.ROOT/mode/'protocol.json'))
    s = _read(A.ROOT/'summary.json')
    check(s)
    assert A.report()==s and not s['passed']
    runs = [s['summary'][m] for m in T.MODES]
    assert [r['stats']['total'] for r in runs]==[14,13,12]
    assert all(r['stats']['median']==r['rate']==1 and r['stats']['zeros']==0 for r in runs)
    assert sum(r['commands'] for r in runs)==8052
    for r in runs:
        assert r['by_type']['deep']==r['by_type']['alert']
        assert r['by_type']['wide']['won']==0
    assert all(r['tick']==8 for r in s['changes']['initial'])
    assert [r['launch'] for r in s['changes']['initial'] if r['net']]==[5468]
    assert [r['launch'] for r in s['changes']['prior'] if r['net']]==[4190,5468]
