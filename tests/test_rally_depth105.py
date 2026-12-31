"""Public movement and certification checks. No renderer, native assets or launcher."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import rally_depth105_live as live
from scripts.continual.rally_depth105 import ROOT


def read(name):
    p = ROOT/name
    if p.suffix == ".gz":
        return json.loads(gzip.decompress(p.read_bytes()))
    return json.loads(p.read_bytes())


def test_camera_and_limits():
    f = np.array([.05,1.05,.55,-.4,-2.5,-.7])
    near = [.11,-1.07,1.03,-.42,-2.6,1.]
    x = live.motion.features(f,22,near)
    assert x.shape == (14,) and np.isfinite(x).all()
    for packet in (None, [.1,-.9,1.,-.4,-2.6,1.], [.1,-1.07,1.,-.4,1.,1.]):
        assert live.motion.features(f,22,packet) is None
    actor = live.Opening(live.Memory((60*np.eye(14)[0],np.ones(17)),False),np.ones((3,5)))
    u = np.full(5,.78)
    for k in range(60):
        pulse = actor.step(u, near if k==22 else None, f if not k else None)
        assert np.max(np.abs(pulse)) <= .8
        if k<22 or k>=44:
            assert np.array_equal(u,pulse)
    assert actor.onset==22 and actor.closed


@pytest.mark.parametrize("risk,clock,expected", [(43.99,.53,0.), (44.,.48,0.), (45.,.49,.5), (51.,.49,1.)])
def test_bounds(risk,clock,expected):
    m = live.Memory((risk*np.eye(14)[0],np.zeros(17)),True)
    f = np.array([.14,1.,clock,.1,-2.5,-.7])
    risk,amount,cue = m.read(f,np.eye(14)[0])
    assert amount==expected
    m.result(cue,False)
    after = m.read(f,np.eye(14)[0])[1]
    assert abs(after-amount)<=.04500001 and bool(after)==bool(expected)


def test_wide_and_recovery_keep_the_prior():
    motion = live.Memory(live.load(set()), True)
    for wide,stop in ((True,False),(False,True)):
        arm = live.Opening(motion,np.ones((3,5)))
        u = np.zeros(5)
        f = np.array([.25 if wide else .01,1.,.49,.1,-2.5,-.7])
        answer = arm.step(u,[.1,-1.07,1.,-.4,-2.6,1.],f,stop)
        arm.outcome(True)
        assert np.array_equal(answer,u) and arm.closed and not motion.lessons


def test_chronology_and_freeze():
    for writes in (False,True):
        m = live.Memory((47*np.eye(14)[0],np.zeros(17)),writes)
        f = np.array([.04,1.,.56,.1,-2.5,-.7])
        x = np.eye(14)[0]
        risk,amount,cue = m.read(f,x)
        assert not m.lessons
        m.result(cue,False)
        assert len(m.lessons)==int(writes)
        assert (m.read(f,x)[1] < amount) == writes


def test_risk_fit_and_measured_pair():
    warning,direction = live.load(set())
    assert np.array_equal(direction,read("margin.json.gz")["mode"])
    risk = read("risk.json")
    assert len(risk["rows"])==101
    for row in risk["rows"]:
        assert np.isclose(row["prediction"],warning@row["x"])
    archive = read("historical.json.gz")["rows"]
    assert len(archive)==120
    active = [x for x in archive if x["active"]]
    assert len(active)==2
    for row in active:
        assert not row["results"]["prior"]["grades"][0]["win"]
        for key in ("online","acquired"):
            result = row["results"][key]
            assert result["grades"][0]["win"] and len(result["grades"])==17
            assert not result["clearance"]["negative"]


def test_stored_audit():
    report = read("summary.json")
    assert report["pilot"]["n"]==192
    counts = report["pilot"]["roles"]
    assert set(counts)=={"online","acquired","prior","frozen"}
    for key in ("online","acquired","frozen"):
        contrast = report["pilot"]["contrasts"][key]
        assert counts[key]["legal"]-counts["prior"]["legal"]==len(contrast["gained"])-len(contrast["lost"])
    for name,digest in report["pins"].items():
        assert not Path(name).is_absolute()
        assert sha256(Path(name).read_bytes()).hexdigest()==digest


def test_all_services_and_shared_actions():
    from scripts.continual import new_matches98 as stream
    recipe = read("new-matches-lock.json")["recipe"]
    assert recipe == stream.Source(2105,192).recipe()
    data = [row for block in range(12) for row in read(f"game-{block:02d}.json.gz")["rows"]]
    assert [x["i"] for x in data] == list(range(192))
    unavailable = 0
    for row in data:
        assert row["roles"]["acquired"]["record"] == "prior"
        assert row["roles"]["online"]["record"] == "prior"
        assert row["roles"]["online"]["onset"] is None
        record = row["records"]["prior"]
        for j,p in enumerate(record["points"]):
            assert (p["card"],p["shot"]) == stream.serve(recipe,row["i"],j)
            sides = [e["side"] for e in p["events"] if e["kind"] == "legal_return"]
            if j+1 < len(record["points"]):
                assert len(sides) < 2 and p["done"]
                unavailable += 1
            else:
                assert sides[:2]==[1,-1]
                assert (len(sides)>2) == record["win"]
                assert (len(sides)>3) == record["answered"]
    assert unavailable == 6
    assert len(data[-1]["roles"]["online"]["state"]["openings"])==9
    assert not data[-1]["roles"]["acquired"]["state"]["openings"]


def test_nominal_and_perturbed_displacement():
    historical = read("historical.json.gz")["rows"]
    active = [r for r in historical if r["active"]]
    mask = lambda r,k: np.array([g["win"] for g in r["results"][k]["grades"]])
    first = np.array([mask(r,"prior") for r in active])
    after = np.array([mask(r,"acquired") for r in active])
    assert (after & ~first).sum() == 6
    assert (~after & first).sum() == 1
    assert not after[:,1:9].any()
    assert not first.all(1).any() and not after.all(1).any()
