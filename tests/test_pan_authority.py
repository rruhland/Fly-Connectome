import numpy as np
from scripts.continual.pan_authority_score import report,ROOT,DATA,_read


def test_original_sweep_limit_is_force_not_no_load_speed():
    r = report()
    saved = _read(ROOT/'results.json')
    assert r['groups']==saved['groups']
    assert r['forward'] and r['reliable'] and not r['ceiling']
    assert sum(g['pan']['force_limit'] for g in r['groups'])==27
    assert sum(g['flight']['correct'] for g in r['groups'])==26
    assert [g['nominal']['forward'] for g in r['groups']]==[7,7]


def test_instrumented_trace_is_native():
    with np.load(DATA) as f:
        a = f['obs']
        assert a.shape==(28,2,13) and f['spin'].shape==(28,2,3)
        assert np.all((a[:,:,4]>=a[:,:,5]-1.e-9)&(a[:,:,4]<=a[:,:,6]+1.e-9))
        assert np.all(a[:,:,8]>2) and np.all(np.linalg.norm(f['spin'],axis=2)>0)
