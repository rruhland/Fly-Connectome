from pathlib import Path
import sys
import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2391_late_audit as V
from scripts.experimental.tt4_transfer_trial import _read,_hash
sys.setrecursionlimit(limit)


def test_deficits_repaid_subject_to_command_limit():
    u = np.zeros((2,6,5))
    u[0,0,:] = -.8
    u[1,:2,:] = .8
    np.testing.assert_array_equal(V.T.splice(u,0),u)
    late = V.T.splice(u,1)
    np.testing.assert_array_equal(late[:,0],[u[0,0]]*2)
    np.testing.assert_allclose(late[1,:,0],[-.8,.8,.8,.8,0.,0.],atol=1.e-15)
    np.testing.assert_array_equal(late[0],u[0])
    assert np.max(abs(late))<=.8


def test_coverage_and_actual_overlap():
    s = V.report()
    assert s==_read(V.ROOT/'summary.json') and not s['passed']
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    n,p = s['nominal'],s['paired']
    assert len(n['base'])==5 and len(p['base'])==3
    keys = ['onset','upward','next']
    assert [len(n[k]['covered']) for k in keys]==[17,14,13]
    assert [len(n[k]['retained']) for k in keys]==[12,9,7]
    assert [len(p[k]['covered']) for k in keys]==[7,6,5]
    assert set(p['upward']['rescues'])-set(n['base'])=={4,12}
    assert n['next']['new']==[0] and p['next']['new']==[14]
