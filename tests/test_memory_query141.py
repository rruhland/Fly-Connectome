"""Early queries, later lessons and interventional histories remain separate."""
from pathlib import Path
import json
import numpy as np
import pytest
from scripts.continual import memory_query141_score as audit
from scripts.continual.memory_query141_score import shift,lab,train,delivery,motor


def one_feature(a):
    return [a]*motor.WIDTH


def test_wrong_history_changes_only_intended_inputs():
    own=motor.Memory()
    donor=motor.Memory()
    own.add(one_feature(1))
    donor.add(one_feature(-1))
    for key in ("flight_changed","body_changed"):
        items=lab.query(key,own,donor).entries
        end=motor.CUE+motor.FLIGHT
        body=items[0][end:-motor.OPTIONS]
        assert all(v==(1 if key=="flight_changed" else -1) for v in body)
        assert all(v==(-1 if key=="flight_changed" else 1) for v in items[0][:end])
        assert all(v==1 for v in items[0][-motor.OPTIONS:])
    assert own.save()==[one_feature(1)] and donor.save()==[one_feature(-1)]


def test_first_only_and_capacity():
    for role,n in (("reset",0),("last",1),("first",1),("carry",motor.CAPACITY)):
        m=motor.Memory(role)
        for k in range(14):
            m.add(one_feature(k))
        assert len(m.entries)==n
        if n:
            assert m.entries[-1][0]==(0. if role=="first" else 13.)
        b=motor.Memory(role)
        b.restore(m.save())
        assert m.save()==b.save()
        with pytest.raises(ValueError):
            b.restore([one_feature(np.nan)])


def test_the_motion_model_receives_neither_a_grade_nor_a_future_observation():
    w,trees,_,_=train.load("regular",set())
    data=lab.study.draw(lab.SEED+40,8,3,True)
    profile=train.PROFILES["regular"]
    _,cues,tapes=lab.review(data,w,profile)
    first=lab.choose(trees,cues)
    # Change every last public lesson, without changing that offer's cue.
    for row in cues:
        row[-1]=(row[-1][0],[one_feature(7)]*len(w))
    assert np.array_equal(first,lab.choose(trees,cues))
    assert (first[:,:,0]==first[0:1,:,0]).all()
    assert tapes.shape[-2:]==(96,26)


@pytest.mark.parametrize("name",("regular","middle"))
def test_predeclared_test_and_clustering(name):
    r=json.loads(audit.OUT.read_bytes())
    assert r["pins"]==delivery.pins(map(Path,r["pins"]))
    assert not r["data"][name]["proceed"]
    with np.load(lab.ROOT/f"switch-{name}.npz",allow_pickle=False) as f:
        x=f["data"][1:,...,1]
        assert x.shape==(5,len(shift.ROLES),128,3,4)
        assert (x[:,:,:,0]==x[:1,:,:,0]).all()
        assert (x[:,-2,:,2]==x[:1,-2,:,2]).all()
        v=(x[:,0,:,1:]>=3).sum(axis=(0,2,3))-(x[:,4,:,1:]>=3).sum(axis=(0,2,3))
        assert audit.effect(v)==r["data"][name]["intervals"]["pooled"]["reset"]["3"]


def test_intervention_does_not_relabel_the_grip_as_the_camera():
    a,(same,material,tilt,arm,drop,all_changed),after=shift.generate(shift.SEED+45)
    assert np.array_equal(arm.lens,same.lens)
    assert not np.array_equal(drop.lens,same.lens)
    assert np.array_equal(arm.p,same.p)
    assert (a.config[:,2]!=arm.config[:,2]).all()
    assert np.array_equal(tilt.p[...,108],-same.p[...,108])
    assert np.array_equal(all_changed.k,arm.k)
    assert np.array_equal(after.config,same.config)
    assert np.array_equal(material.p[...,108],same.p[...,108])
