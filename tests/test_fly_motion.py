import json
import numpy as np

from scripts.continual import fly_motion as m, fly_score as f


def test_rotation_preserves_hex_radius_and_edges():
    for turns in range(6):
        assert {m.rotate(u,v,turns) for u,v in m.HEX}==set(m.HEX)
    weights,eyes,cells = m.wiring()
    assert weights.shape==(65*37,65*37) and len(cells)==8 and len(eyes)==8*37
    rotated = m.wiring(43001)[0]
    assert weights.nnz==rotated.nnz
    assert (weights!=rotated).nnz>0
    for matrix in (weights,rotated):
        assert abs(matrix).sum(axis=1).max()<1.00001


def test_missing_label_does_not_change_proposal_or_train():
    frames = [[i,1.] for i in range(7)]
    rest = frames.copy()
    rest[4] = None
    h,target,idx = m.windows(rest)
    assert idx==[3] and np.isnan(target[0]).all()
    np.testing.assert_array_equal(h,m.windows(frames)[0][:1])
    prior = np.eye(2),np.ones((2,2))
    err,now = f.episode(np.array([[3.,2.]]),target,prior,True)
    assert err.size==0
    for a,b in zip(prior,now):
        np.testing.assert_array_equal(a,b)


def test_least_squares_forecasts_precede_update():
    x = np.arange(20).reshape(10,2)/10
    y = x[:,::-1]
    p = np.eye(2),np.zeros((2,2))
    err,(inv,w) = f.episode(x,y,p,True)
    assert err[0]==np.linalg.norm(y[0])
    np.testing.assert_allclose(w,np.linalg.solve(x.T@x+np.eye(2),x.T@y))
    np.testing.assert_array_equal(p[1],np.zeros((2,2)))


def test_archive_readout():
    with np.load(m.ROOT/'features.npz') as d:
        h=d['history'][:10]
        np.testing.assert_allclose(m.response(h),d['fly'][:10],atol=1.e-6)
        np.testing.assert_allclose(m.response(h+100),d['fly'][:10],atol=1.e-6)
    assert f.report()==json.loads((m.ROOT/'results.json').read_text())
