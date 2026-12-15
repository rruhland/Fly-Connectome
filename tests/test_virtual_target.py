import numpy as np
from scripts.continual import virtual_score as s


def test_only_position_changes():
    a = s.ACTIONS
    assert len(set(map(tuple,a)))==len(a)==27
    assert not a[0].any() and not a[:,3:].any()
    np.testing.assert_allclose(np.abs(a[:,:3]).max(0),[.08,.12,.08])


def test_recount_motion_limits():
    out = s.report()
    assert s._read(s.ROOT/'results.json')==out
    assert sum(p['all']['miss'] for p in out['panels'].values())==47
    for p in out['panels'].values():
        for k in ('contact','legal','stable'):
            a = p['all'][k]
            assert len(a['rescued'])==p['high'][k]['missed']['any']+p['low'][k]['missed']['any']
            assert a['ceiling']['stock']+a['gained'][a['best']]-a['lost'][a['best']]==a['total']
            assert a['total']<=a['ceiling']['any']
            assert a['ceiling']['single']>=max(a['ceiling'][axis] for axis in 'xyz')
