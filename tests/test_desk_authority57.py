import numpy as np

from scripts.continual import desk_authority57 as t, desk_authority57_score as audit


def test_braking_limited():
    start=np.array([0,1,3,0])
    stop=np.array([37,13,33,11])
    rng=np.random.default_rng(384)
    logits=rng.normal(1.,40.,size=(4,37,3))
    logits[0]*=0
    logits[0]+=20
    path=t.compile_rates(logits,start,stop)
    assert path[0,:,1].max()==34
    for v,a,b in zip(path,start,stop,strict=True):
        assert audit.within(v,a,b)
        np.testing.assert_array_equal(np.diff(v[b-1:],axis=0),0.)


def test_outside_window():
    a=np.zeros((60,5))
    a[2,1]=1
    assert not audit.within(a,3,6)
    a[2,1]=0
    a[7,3]=1
    assert not audit.within(a,3,6)
    a[7,3]=0
    a[4,2]=5
    assert not audit.within(a,3,6)


def test_minimum_matters():
    a=np.zeros((2,3,1))
    a[0,:,0]=[6,6,0]
    a[1,:,0]=[3,3,3]
    assert t.reward(a)[0]<t.reward(a)[1]


def test_all_witnesses():
    record=t.delivery.read(t.ROOT/"witness.json.gz")["results"]
    for k,count in [("prior",6),("joint",14)]:
        runs=np.array([[item["powers"][0] for item in arm] for arm in record[k]])
        assert runs.shape==(3,54) and (runs.min(0)>=2).sum()==count
