from copy import deepcopy

import numpy as np
import pytest

from scripts.continual import desk_stress49 as job, desk_stress49_reissue as audit
from scripts.continual import desk_stress49_score as score


def test_ballistic_origin():
    a=np.array([[.02,-.01,.09],[.08,.3,-1.73]])
    p,v,t=job.release(a)
    assert v[2]==0. and t>0 and p[2]>.09 and p[1]<a[0,1]
    np.testing.assert_allclose(p+t*v-[0.,0.,4.905*t*t],a[0])
    np.testing.assert_allclose(v-[0.,0.,9.81*t],a[1])
    with pytest.raises(ValueError):
        job.release([p,v])


def test_shared_first_offer():
    d=job.delivery.read(job.ROOT/"proxy-same-0.json.gz")
    i=d["histories"]["carry"][0]["row"]
    assert i==d["histories"]["frozen"][0]["row"]==d["histories"]["first"][0]["row"]
    assert d["histories"]["stock"][0]["row"]!=i


def test_reissue_without_grade_and_contradict_receipt():
    d=job.delivery.read(job.ROOT/"mjpg-same-0.json.gz")
    r=d["rows"][d["histories"]["carry"][0]["row"]]
    def observe(log):
        model=job.live.prior.player("curve")
        agent=job.agent(model,np.load(job.previous.MOTOR)["params"])
        return audit.reissue(log,agent)
    reading,tape=observe(r["log"])
    np.testing.assert_array_equal(tape,r["command"])
    log=deepcopy(r["log"])
    log[2][2][1]+=.0001
    with pytest.raises(AssertionError):
        observe(log)


def test_pair_margin_and_omission():
    a=dict(combined=[7,4,2,1],combined50=[6,4,1],coast=6.,measured=[1.,1.,2.,3.])
    check=score.check(a,a,{"combined":{"omitted":0}})
    assert not check.pop("more_pairs") and all(check.values())
