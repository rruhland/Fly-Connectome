import json
from pathlib import Path
import numpy as np
import pytest

from scripts.continual import rival_guarded as study, rival_guarded_score as score
from scripts.continual import rival_guarded_witness as replay


def test_court_context_restores_static_controller():
    original = (study.job.ROOT, study.proof.ROOT, study.job.DECK, study.job.controller)
    with study.court("next") as (_, _, models, pins):
        assert study.proof.ROOT==study.job.ROOT==study.ROOT
        assert study.job.pins(map(Path,pins))==pins
        assert len(models)==2 and models[0][-1]=="learned"
        assert study.job.controller("next") is study.learner
    assert original==(study.job.ROOT,study.proof.ROOT,study.job.DECK,study.job.controller)


def test_wrong_input_and_corrupt_cache(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path/"source"
    source.write_text("receipt")
    inputs = {source}
    called = []
    def create():
        called.append(True)
        return [{"score":3}], [{"closest":0.}], 2., {"q":np.arange(7)}
    cache = tmp_path/"cache"
    data,a = replay.checkpoint(cache,inputs,create)
    a["q"][0] = 5
    loaded,b = replay.checkpoint(cache,inputs,create)
    assert data==loaded and b["q"][0]==0 and len(called)==1
    source.write_text("revised receipt")
    replay.checkpoint(cache,inputs,create)
    assert len(called)==2
    (cache/(replay.pinset(inputs)+".npz")).write_bytes(b"x")
    with pytest.raises(ValueError):
        replay.checkpoint(cache,inputs,create)


def test_avoid_accidental_overwrite(tmp_path):
    p = tmp_path/"record"
    replay.dump(p,[2,4])
    replay.dump(p,[2,4])
    with pytest.raises(AssertionError):
        replay.dump(p,[4,2])
    assert json.loads(p.read_bytes())==[2,4]


@pytest.mark.parametrize("panel",study.pressure.PANELS)
def test_evidence(panel):
    data = json.loads((study.ROOT/"summary.json").read_bytes())["panels"][panel]
    assert data["checks"]==score.assess(data)
    files=set()
    clearance,_ = score.shadow.checked(study.ROOT/f"clearance-{panel}.json",24,files)
    assert clearance==data["clearance"]
    assert clearance["native"]["scores"]==data["data"]["scores"]
    assert clearance["native"]["total"]==data["data"]["total"]
    assert len(data["paired"]["pressure"]["rows"])==24
    with study.court(panel):
        pts=list(study.proof.cases(panel,files))
        assert len(pts)==data["data"]["shots"]
        for (first,decision,cue),p,t,meta,obs in pts:
            assert (first is None)==(decision is None)==(meta["j"]==0)
            np.testing.assert_array_equal(obs["q"],cue["q"][:5])
            assert t==cue["index"][3]
            assert p["obs"][t][1]==obs["x"]


def test_motion_screen():
    rec = dict(data=dict(complete=24,zeros=0,median=6,total=150),
               motion_ratios=dict(measured=dict(rms=1.,rapid_rate=.9,jerk=1.)),
               clearance=dict(games_affected=0),pressure_clear=dict(total=120))
    assert all(score.assess(rec).values())
    rec["motion_ratios"]["measured"]["rapid_rate"]=1.061
    assert not score.assess(rec)["measured"]
    rec["clearance"]["games_affected"]=1
    assert not score.assess(rec)["clearance"]
