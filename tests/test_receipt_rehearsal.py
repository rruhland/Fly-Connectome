import json

import numpy as np
import pytest

from scripts.continual import receipt_rehearsal_score as score
from scripts.continual.receipt_rehearsal_panel import active,test,sim,motor,practice


def model():
    return motor.Response(np.array(sim.bank(set()).weights)[:,:9])


def test_choice_no_tie_breaking_bonus():
    grades=np.zeros((9,12,4))
    best,gain=motor.choose(grades)
    assert best==0 and np.all(gain==0.)
    grades[2,:,0:3]=1.
    assert motor.choose(grades)[0]==2


def test_observation_limits_and_constant_targets():
    m=model()
    clock=np.arange(6)/30.
    z=np.zeros((6,3))
    with pytest.raises(ValueError):
        m.observe(clock,z,clock[:-1]+.045,z[:-1])
    m.observe(clock,z,clock[:-1]+.015,z[:-1])
    assert m.valid==m.arm.n==0
    m.observe(clock,z,clock[:-1]+.015,np.ones((5,3)))
    assert m.valid==1 and m.arm.n==5


def test_ignore_evaluation_and_after_expiry():
    a,b=model(),model()
    row=test.read(test.ROOT/"desk-0.json.gz")["histories"]["same_carry"][0]
    practice.observe(a,row)
    row["q"][60:]=[[2300]*3]*16
    row["command"][-1]=[999]*5
    row.pop("power")
    row.pop("strict")
    row.pop("hits")
    practice.observe(b,row)
    np.testing.assert_array_equal(a.arm.weights,b.arm.weights)
    assert b.arm.n==59


def test_same_policy_first_and_rehearsal():
    data=test.read(practice.ROOT/"panel-0.json.gz")
    for name in test.fit.CHOICES:
        rows=data["histories"][name+"_full"]
        for key in score.MODES:
            assert rows[0]["command"]==data["histories"][name+"_"+key][0]["command"]
        actor=active.prior.advance(active.prior.player("curve"),rows[0])
        response=model()
        practice.observe(response,rows[0])
        proposal,result,detail=practice.rehearse(actor,response,202351)
        np.testing.assert_array_equal(proposal,actor.weights())
        assert detail==rows[1]["update"]
        np.testing.assert_array_equal(result,rows[1]["weights"])


def test_complete_study_denominators():
    records=[test.read(practice.ROOT/f"panel-{i}.json.gz") for i in range(8)]
    d=json.loads(score.OUT.read_bytes())
    assert d["panels"]==score.summary(records)
    assert d["passes"]=={key:score.assess(d["panels"],key) for key in ("half","full")}
    for k,v in d["panels"]["all"].items():
        assert v["total"]["n"]==72
        if k!="frozen":
            assert v["total"]["learned"]>0
