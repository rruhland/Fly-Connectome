"""Smoke tests of the public controller, support and matched CL2126 accounting."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import json
import gzip

import numpy as np
import pytest

from scripts.continual import match_skill126 as motor
from scripts.continual import match_skill126_live as player
from scripts.continual import match_skill126_score as score

ROOT = Path("artifacts/cl2126_match_skill")


@lru_cache(maxsize=1)
def skill():
    return player.load(set()),player.wide.load(set()),np.load(motor.MODEL)["limits"]


@pytest.mark.parametrize("lateral,taken",[(.1999,False),(.20,True),(-.22,True)])
def test_advance_needs_receipt_and_five_inward_reads(monkeypatch,lateral,taken):
    model = SimpleNamespace(high=(None,None,None,None))
    drive = player.Early(model,None)
    packet = [0.,.61,1.42,0.,-2.6,.1]
    monkeypatch.setattr(player.advance.cal,"forecast",lambda *a:np.array([lateral,1.28,.61,0.,-2.2,1.,7.]))
    monkeypatch.setattr(drive,"approach",lambda *a:np.ones((46,5))*.2)
    for tick in range(10):
        u = drive.begin(tick==5,packet,[0.,-1.,-1.5,1.,0.],np.zeros(5))
        assert (u is not None)==(taken and tick==9)
    assert (drive.used==9)==taken


def test_mirrored_public_key_and_rates():
    model,_,limits = skill()
    f = np.array([.21,1.04,.44,-.2,-3.2,1.])
    q = np.array([.1,-1.6,-1.5,1.34,-.71])
    prev = q-.002
    rate = np.array([.1,.2,.1,-.3,.1])
    x,s = motor.key(f,q,prev,q,rate)
    flip = [-1.,1.,1.,1.,-1.]
    y,t = motor.key(f*[-1.,1.,1.,-1.,1.,1.],*(motor.movement.reflect(a,-1.) for a in (q,prev,q)),
                    rate*flip)
    assert s==-t
    np.testing.assert_allclose(x,y,atol=1.e-12)
    z,_ = model.timed.read(x,s)
    u = motor.rates(z,f,q,rate,model.timed.lag,limits)
    assert u.shape==(42,5) and np.isfinite(u).all() and np.max(abs(u))<=.8


def test_cue_revision_preserves_the_first_four_actions():
    transfer,prior,limits = skill()
    rows = json.loads(gzip.decompress((ROOT/"development.json.gz").read_bytes()))["rows"]
    row = next(r for r in rows if r["index"]==["2077","carry",16,0,3])
    p = row["public"]
    old = row["options"]["old"]
    drive = player.Revision(transfer,prior,limits,p["f"],p["prev"],p["last"])
    ref = np.array(p["ref"])
    for k,x in enumerate(p["x"]):
        u = drive.step(x,old["q"][k],ref,old["tape"][k])
        if k<4:
            np.testing.assert_array_equal(u,old["tape"][k])
            assert drive.use is None
        ref = np.clip(ref+limits[0]*np.array(u),*limits[1:])
    assert drive.use
    np.testing.assert_allclose(u,row["options"]["timed"]["tape"][4],atol=1.e-8,rtol=0.)


def test_prior_win_and_robustness_are_scored_separately():
    def flag(v):
        return {"grades":[{"hit":True,"win":w} for w in v]}
    def record(i,a,b):
        return {"index":["demo","carry",i,0,1],"mode":"rear",
                "options":{"old":flag(a),"new":flag(b)}}
    rows = [record(1,[0,0,0],[1,1,1]),record(2,[1,0,0],[0,0,0]),record(3,[0,0,1],[1,0,1])]
    r = score.paired(rows,"new")
    assert r["legal"]["gained"]==2 and r["legal"]["lost"]==1
    assert r["legal"]["trimmed"]==0
    assert r["stable"]["gained"]==1 and not r["stable"]["lost"]
