from pathlib import Path
import json

import numpy as np
import pytest

from scripts.continual import joint_clock87 as rig
from scripts.continual.joint_clock87 import play,c,body


@pytest.fixture(scope="module")
def source():
    p,view,k=play.practice.prepare("proxy-same",3)
    d=rig.play.delivery.read(play.ROOT/"desk.json.gz")
    rows=d["groups"]["carry"][24:32]
    return p,k,rows


def test_signed_blade_and_neutral_clock(source):
    p,k,rows=source
    for j,r in enumerate(rows):
        u=np.asarray(r["command"])[None]
        world=rig.Court(p[j],k,[0,0,0])
        old=rig.stance.Court(p[j],k,[0,0,0])
        a=world.advance(u,dense=True)
        b=old.advance(u,dense=True)
        np.testing.assert_allclose(a,b,rtol=0.,atol=2e-9)
        np.testing.assert_allclose(c.contacts(a),c.contacts(b),rtol=0.,atol=2e-9)
        if j==0:
            for key in rig.NAMES[1:]:
                arm=rig.Court(p[j],k,[0,0,0],tool=key)
                earlier=rig.earlier.play(p[j:j+1],b[0,:,-1,2:5],key)
                test=arm.advance(u,dense=True)
                np.testing.assert_allclose(test.reshape(-1,26),earlier[0,1:],rtol=0,atol=2e-9)


def test_continuity_through_preparation_contact_and_expiry(source):
    p,k,rows=source
    for law,ack in (("coupled",.007602),("omit_44",.01837),("coalesce",.007602)):
        model=body.bodies()[law]
        r=rows[3]
        setting=np.array(r["stance"])
        u=np.array(r["command"])[None]
        start=rig.Court(p[3],k,setting,law=model,delay=ack,hold=7)
        np.testing.assert_array_equal(start.start[0,c.BALL],p[3,115:118])
        np.testing.assert_array_equal(start.start[0,c.VELOCITY],p[3,118:121])
        np.testing.assert_array_equal(start.start[0,c.FACE],start.pre[-1,-1,c.FACE])
        assert np.all(start.pre[...,c.NUMBER]==0)
        result=start.advance(u,dense=True)
        targets=np.vstack([start.prefix,u[0,:,1:4]+setting])
        table=np.zeros((len(targets),6))
        table[:,1:3]=[ack,1./30.-ack]
        table[:,3:]=targets
        check=body.replay(model,table)
        feedback=np.vstack([start.pre[:,-1,2:5],result[0,:,-1,2:5]+start.offset])
        np.testing.assert_allclose(feedback,check,rtol=0.,atol=1.e-9)
        arm=rig.Court(p[3],k,setting,law=model,delay=ack,hold=7)
        block=np.stack([arm.step(v,dense=True) for v in u.transpose(1,0,2)],axis=1)
        np.testing.assert_array_equal(block,result)


def test_invalid_inputs_and_causal_prefix(source):
    p,k,rows=source
    with pytest.raises(ValueError):
        rig.Court(p[0],k,[0]*3,delay=.001)
    with pytest.raises(ValueError):
        rig.Court(p[0],k,[0]*3,law=body.bodies()["coupled"],delay=.04)
    a=rig.Court(p[0],k,[0]*3,law=body.bodies()["coupled"])
    b=rig.Court(p[0],k,[0]*3,law=body.bodies()["coupled"])
    with pytest.raises(ValueError):
        a.step([[0,35,0,0,0]])
    x=a.step([[0,4,4,4,0]],dense=True)
    y=b.step([[0,0,0,0,0]],dense=True)
    assert np.array_equal(x[:,x[0,:,0]<=.007602],y[:,y[0,:,0]<=.007602])
    assert not np.array_equal(a.advance(np.ones((1,5,1))*[0,4,4,4,0]),b.advance(np.zeros((1,5,5))))


def test_stored_histories_and_all_receipt_comparisons():
    from scripts.continual import joint_clock87_score as score
    d=json.loads(score.OUT.read_bytes())
    assert score.delivery.pins(map(Path,d["pins"]))==d["pins"]
    assert set(d["panels"])==set(score.SETS)
    for k,report in d["panels"].items():
        rows=score.delivery.read(rig.ROOT/f"{k}.json.gz")
        assert report["checked"]==4*64*60
        assert report["all"]==score.audit.summarize(rows)["all"]
        assert set(rows["groups"])==set(score.ROLES)
        for role,records in rows["groups"].items():
            assert score.paired(records)==report["preparation"][role]
            for r in records:
                assert r["prep"]["ref"]==r["stance"]
                assert r["start"]>0
                assert r["before"] is not None
                if role=="legacy":
                    assert r["stance"]==[0,0,0]
                if role=="frozen":
                    assert r["trace"]==r["retained"]
    assert d["panels"]["signed"]["mechanical"]["changed"]==0
