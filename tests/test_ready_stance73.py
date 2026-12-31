import json

import numpy as np
import pytest

from scripts.continual import ready_stance73_score as audit
from scripts.continual.ready_stance73_score import app,play,learned,delivery
from scripts.continual.ready_stance73_play import stance,bank,c,sim

@pytest.fixture(scope="module")
def captures():
    return bank.records(set())


def test_ball_and_base_frame_unchanged(captures):
    p,k,rows=captures
    u=np.tile([0,-8,-8],(len(p),1))
    base=sim.Court(p,k)
    world=stance.Court(p,k,u)
    np.testing.assert_array_equal(base.start[:,c.BALL],world.start[:,c.BALL])
    np.testing.assert_array_equal(base.start[:,c.VELOCITY],world.start[:,c.VELOCITY])
    assert np.all(np.linalg.norm(base.start[:,c.FACE]-world.start[:,c.FACE],axis=1)>.001)
    assert (world.start[:,10]<base.start[:,10]).all()
    zero=np.zeros((len(p),15,5))
    np.testing.assert_array_equal(base.advance(zero,dense=True),
                  stance.Court(p,k,np.zeros_like(u)).advance(zero,dense=True))
    with pytest.raises(ValueError):
        world.advance(zero-[0,0,27,0,0])
    with pytest.raises(ValueError):
        stance.Court(p,k,[25,0,0])


def test_ready_geometry_matches_rest_after_actual_simulated_approach(captures):
    p,k,_=captures
    targets=np.array([[0,0,0],[0,3,3],[0,16,16],[0,-16,-16],[16,-16,-16]])
    n=len(targets)
    dry=sim.Court(p[:n],k[:n])
    requested=np.zeros((n,160,5))
    for i,t in enumerate(targets):
        q=play.initialization(t)
        requested[i,:len(q),1:4]=q
        requested[i,len(q):,1:4]=t
    final=dry.advance(requested)[:,-1]
    moved=stance.Court(p[:n],k[:n],targets)
    np.testing.assert_allclose(final[:,6:12],moved.start[:,6:12],atol=2.e-8,rtol=0.)
    np.testing.assert_allclose(final[:,2:5],moved.offset,atol=1.e-10,rtol=0.)
    for level in range(-24,25):
        q=play.initialization(np.array([0.,level,level]))
        v=np.diff(q,axis=0)
        assert np.max(abs(v),initial=0)<=3 and not v[-1].any()
        assert np.max(abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))),initial=0)<=2


def test_learned_prior_and_receipts():
    params,_=app.weights()
    arms={k:app.memory.Memory(params,k) for k in app.ROLES}
    for k,m in arms.items():
        p=m.propose()
        base=m.save()
        m.receive(None,p)
        assert m.save()==base
        m.receive([0.,.25],p)
        if k in ("frozen","legacy","earlier"):
            assert m.save()==base
        else:
            assert m.n==1
        again=m.save()
        m.receive([-.08,.10],m.propose())
        if k=="first":
            assert m.save()==again
    assert arms["carry"].propose()[1]<arms["frozen"].propose()[1]<arms["opposite"].propose()[1]
    with pytest.raises(ValueError):
        arms["carry"].receive([0.,.2],[1,2,3])


def test_estimator_and_counterfactual_selection():
    data=json.loads(learned.OUT.read_bytes())
    for k,x in learned.fit(*learned.examples()).items():
        np.testing.assert_allclose(data[k],x,atol=1.e-12,rtol=1.e-12)
    report=json.loads(bank.REPORT.read_bytes())
    with np.load(bank.TAPE) as saved:
        check=bank.summarize(saved["results"],saved["candidates"])
        for k in ("fixed","within_room","per_offer","zero","progress"):
            assert report[k]==check[k]
    assert report["zero"]["totals"]==[36,7,0,0,43,21]


def test_exactly_the_same_neutral_desk_history(captures):
    _,_,rows=captures
    d=delivery.read(app.ROOT/"desk.json.gz")
    for a,b in zip(d["groups"]["legacy"],rows,strict=True):
        for k in ("start","end","hits","command","combined","log","before","after","held_axes"):
            assert a[k]==b[k]


def test_all_pairs_and_frozen_counts():
    results=json.loads(audit.OUT.read_bytes())
    for mode in app.MODES:
        d=delivery.read(app.ROOT/(mode+".json.gz"))
        r=results["panels"][mode]
        assert r["all"]==audit.summarize(d)["all"]
        for k,rows in d["groups"].items():
            for row in rows:
                if k=="frozen":
                    assert row["retained"]==[0,0.,0.]
                if k=="first":
                    assert row["retained"][0]<=1
            assert len(rows)==(64 if mode=="desk" else 144)
