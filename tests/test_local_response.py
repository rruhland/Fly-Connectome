import numpy as np
from scripts.continual.local_response import Stroke,Response,ROOT
from scripts.continual.impact_readout import _read,digest


def test_incremental_ridge():
    rng = np.random.default_rng(11)
    m = Response()
    states,targets = [],[]
    for _ in range(24):
        s = Stroke(np.eye(3),rng.normal(size=3),rng.normal(size=3),rng.normal(size=3)*.03)
        residual = rng.normal(size=3)
        m.update(s,s.prior+residual)
        states.append(s.local)
        targets.append(np.clip(residual,-1.,1.))
    X = np.asarray(states)
    ref = np.linalg.solve(X.T@X+2*np.eye(X.shape[1]),X.T@targets)
    np.testing.assert_allclose(m.coef,ref,atol=1.e-12)


def test_response_does_not_pass_all_transfers():
    r = _read(ROOT/'results.json')
    assert all(digest(k)==v for k,v in r['pins'].items())
    assert not r['advance'] and not r['update']
    assert [r['groups'][k]['scores']['prior']['n'] for k in ('earned','later','sweep')]==[46,58,73]
