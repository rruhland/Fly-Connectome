import json

import numpy as np
import pytest

import sys

# The historical simulation modules import a long chain of pinned studies.
_old = sys.getrecursionlimit()
try:
    sys.setrecursionlimit(max(_old,6000))
    from scripts.continual import directional_response as d, directional_response_score as exp
finally:
    sys.setrecursionlimit(_old)


def test_single_command_and_time_alignment():
    u = np.zeros((14,3))
    u[1] = 1.
    w = np.arange(1.,10.)[None]*np.ones((3,1))
    y = d.predict(u,d.model([w,w]))
    np.testing.assert_allclose(y[:,0],np.r_[0.,.04+np.arange(9),[9.]*4])
    assert (y[0]==0).all()


def test_direction_local_and_settled():
    u = np.zeros((16,3))
    u[1] = [6,-3,0]
    u[3] = [-2,1,2]
    u[4] = [2,2,-2]
    np.testing.assert_array_equal(d.signed(u).sum(0),u)
    np.testing.assert_array_equal(d.signed(u)[2].sum(0),[6,0,2])
    w = np.array(json.loads(d.BASE.read_bytes())["gain"])
    for k in ("lead","delay","signed"):
        y = d.predict(u,d.model([w,w],k))
        np.testing.assert_allclose(y[-1],u.sum(0)*w[:,-1],atol=1.e-12)
        np.testing.assert_allclose(y[:,1],d.predict(u,d.model([w,w]))[:,1])
    with pytest.raises(ValueError):
        d.model([w,w],"guess")


def test_fit_on_records_and_unseen_direction():
    desk,models = d.archive()
    data = exp.pair.read(d.RESULT)
    assert desk["pins"]==data["desk"]["pins"]
    for name,z in models.items():
        np.testing.assert_allclose(data["curves"][name],z,rtol=0.,atol=1.e-13)
        np.testing.assert_array_equal(exp.normalize(z)[:,:,-1],np.ones((3,3)))
    np.testing.assert_array_equal(models["pool"][0],models["pool"][1])


def test_dynamics_match_on_identical_kernels():
    _,i,film,e,_ = next(exp.old.challenge(exp.old.weak,[]))
    x = e["control"][None]
    p = e["p"][0]
    uniform = np.stack([p[31:58].reshape(3,9)]*3)
    with exp.runtime(None) as (play,sim):
        u,q = play(p,e,x,e["state"][None].copy())
        hits = sim(p,u,e["setup"])
    with exp.runtime(uniform) as (play,sim):
        v,r = play(p,e,x,e["state"][None].copy())
        np.testing.assert_array_equal(u,v)
        np.testing.assert_allclose(r,q,atol=1.e-12)
        np.testing.assert_allclose(hits,sim(p,v,e["setup"]),atol=1.e-12)
    np.testing.assert_allclose(exp.measured(p,u[0],uniform)[:-1,1:4],q[0],atol=1.e-10)


def test_archived_controls():
    a = exp.pair.read(d.RESULT)
    for key,r in a["report"].items():
        for k,stats in r.items():
            rows = [v[k] for v in a["rows"][key]]
            assert len(rows)==24 and sum(s["n"] for s in rows)==stats["n"]
            assert sum(min(s["shifts"]) for s in rows)==stats["floor"]
            assert all(s["high"]<=s["n"] for s in rows)
