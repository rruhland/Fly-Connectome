"""CL1984. Causal change, movement identity, displaced responses and re-serves."""
import gzip
import json
import sys
import numpy as np
import pytest


@pytest.fixture(scope="module")
def study():
    sys.setrecursionlimit(max(6800,sys.getrecursionlimit()))
    from scripts.continual import rival_rise_transfer as job
    return job


def test_no_evidence_across_side_or_time(study):
    m=study.study.model
    nominal=np.arange(230,dtype=float).reshape(46,5)/1000.
    f=np.array([.19,1.,.43,0.,-3.,0.])
    class Dummy:
        def goal(self,*_):
            return np.r_[np.zeros(10),20.],1.5
    limits=np.array([np.ones(5),-np.ones(5),np.ones(5)])
    def proposal(k,other):
        return m.update(Dummy(),"wide",f,np.zeros(5),None,limits,"local",nominal,
                         ("delay",1.),(k,other),None,None)
    for k,x in ((10,-f),(10,np.zeros_like(f)),(10,f*np.nan),(20,f),(3,f)):
        assert proposal(k,x) is nominal


@pytest.mark.parametrize("transfer",[False,True])
def test_all_changed_strokes_keep_their_prior_public_prefix(study,transfer):
    path=study.OUT if transfer else study.study.PILOT
    with gzip.open(path) as f:
        d=json.load(f)
    panels=d["panels"]
    assert {k:len(v) for k,v in panels.items()}==({"1979":32} if transfer else {"909":39,"914":30,"1970":36})
    rows=[r for v in panels.values() for r in v]
    for r in rows:
        assert len(r["map"])==len(r["answers"])==len(d["roles"])
        tapes=np.asarray(r["commands"])
        assert tapes.shape[1:]==(46,5) and np.isfinite(tapes).all()
        assert r["kind"] in ("wide","low")
        k=r["update"][0]
        for (variation,method,_),index in zip(d["roles"],r["map"],strict=True):
            if method!="keep":
                assert variation=="local"
                np.testing.assert_array_equal(tapes[index,:k],tapes[r["map"][2],:k])
    y=np.array([[a["win"]for a in r["answers"]] for r in rows])
    if transfer:
        np.testing.assert_array_equal(y[:,:,0].sum(0),[24,24,24,25])
        np.testing.assert_array_equal(y.all(2).sum(0),[24,23,24,25])
        assert np.array_equal(y[:,1,0],y[:,2,0])
    else:
        assert ((y[:,2,0].sum(),y[:,2].all(1).sum())==(96,91))
        assert not ((y[:,4:,0].sum(0)>=96)&(y[:,4:].all(2).sum(0)>=91)).any()


@pytest.mark.parametrize("slot,n",[(0,295),(1,325)])
def test_no_snapshot_key_collision(study,slot,n):
    src=study.study.ROOT/f"cuts-{slot}.npz"
    with np.load(src,allow_pickle=False) as z:
        index=z["index"]
        assert len({tuple(x) for x in index})==len(index)==n
        assert z["q"].shape==z["prev"].shape==z["ref"].shape
        assert np.isfinite(z["state"]).all()
