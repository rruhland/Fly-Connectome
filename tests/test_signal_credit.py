import numpy as np
from scripts.continual import signal_score as score
from scripts.continual.signal_credit import Guarded,Player,tool


def test_guard_preserves_measurements():
    m = Guarded()
    m.total = np.array([-5.,0.])
    x,active = m.read()
    assert not active and np.all(x==0)
    np.testing.assert_array_equal(m.total,[-5.,0.])
    m.total = np.array([-20.,15.])
    x,active = m.read()
    assert active
    np.testing.assert_allclose(x,[-.2,.15])


def test_independent_update_masks():
    model = tool.Practice(np.zeros((2,6)),np.zeros((2,5)))
    for name in ('surface_win','surface_fault','tool_win','tool_fault'):
        for y in (0,1):
            a = Player(None,None,model,name)
            a.pending = np.ones((6,2)),np.zeros(6),.7*np.eye(3)+.1
            a.write(np.ones(6),y)
            keep = name.endswith('win')==bool(y)
            assert a.surface.n==int(keep or name.startswith('tool'))
            assert (not np.allclose(a.tool.prob,1/3))==(keep or name.startswith('surface'))


def test_signal_results():
    d = score.report()
    assert d==score._read(score.ROOT/'results.json')
    for panels in d['scores'].values():
        for k,s in panels[-1].items():
            assert sum(x[k]['legal'] for x in panels[:-1])==s['legal']


def test_nominal_protection_and_simultaneous_change():
    for slot in range(3):
        d = score._read(score.ROOT/f'slot-{slot}.json')
        i = d['roles'].index('gate')
        for r in d['rows']:
            if r['mode']=='regular':
                assert r['choice'][i]==r['choice'][d['roles'].index('tool')]
                if not slot:
                    assert bool(r['award'][i])==bool(r['award'][d['roles'].index('reset')])
            else:
                assert bool(r['award'][i])==bool(r['award'][d['roles'].index('full')])
