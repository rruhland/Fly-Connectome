"""CL1770. Check timing, independence, source locks and measured outcomes."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import bounce_alternative as study
from scripts.continual import bounce_alternative_score as screen
from scripts.continual import bounce_alternative_trial as trial
from scripts.continual import bounce_alternative_summary as replay


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def check_sources(record):
    assert record["pins"] == replay.pins(map(Path,record["pins"]))


def test_current_feedback_cannot_revise_earlier_inputs_or_safety():
    rng = np.random.default_rng(60)
    x = rng.normal(size=(5,35))
    gains = np.stack((np.zeros(study.DIM),rng.normal(size=study.DIM)))
    h = np.arange(4,-1,-1.)
    v = study.rates(x,h,gains)
    np.testing.assert_array_equal(v[0],x)
    np.testing.assert_array_equal(v[1,:,:2],x[:,:2])
    h[-1] += 5
    other = study.rates(x,h,gains)
    np.testing.assert_array_equal(v[:,:-1],other[:,:-1])
    assert not np.array_equal(v[1,-1],other[1,-1])
    assert study.rates(x[:0],h[:0],gains).shape == (2,0,35)
    with pytest.raises(ValueError):
        study.rates(x,h[:-1],gains)


def test_equal_height_span_includes_interior_and_failed_returns_cost_maximum():
    h = np.zeros((3,3,4,7))
    stamp = np.array([.49,.50,.51])
    h[:,:,1,3] = stamp[:,None]
    h[:,:,1,6] = 1.+(.50-stamp[:,None])*9.81/2.
    h[1,1,1,6] += .030*9.81/2
    h[2,2,1,3] = 0.
    valid,enter,returned = study.spans(h)
    np.testing.assert_array_equal(valid,[True,True,False])
    np.testing.assert_allclose(enter[:2],[20.,20.])
    np.testing.assert_allclose(returned[:2],[0.,30.],atol=1.e-10)
    n = np.ones((3,3),dtype=int)
    np.testing.assert_allclose(study.cost(h,n),[0.,.5,1.],atol=1.e-10)
    n[1,0] = 0
    assert study.cost(h,n)[0] == 1.


def test_score_control_ignores_mechanical_span():
    n = np.ones((1,3,2))
    motion = np.zeros((1,2))
    loss = np.array([[.9,.3]])
    w = np.zeros((2,*study.DIM))
    np.testing.assert_array_equal(study.objective(n,n,motion,loss,w,0),[0.,0.])
    np.testing.assert_allclose(study.objective(n,n,motion,loss,w,1.5),[0.,.9])


def test_locked_controls_and_measured_spans():
    fit = json.loads(study.FIT.read_bytes())
    d = load(screen.OUT)
    assert sha256(study.PROTOCOL.read_bytes()).hexdigest() == study.LOCK
    assert fit["attempts"]==72 and len(d["rows"])==88
    for model in fit["fits"].values():
        assert len(model["trace"])==16
    for value in (fit,d):
        check_sources(value)
    previous = load(study.ROOT.parent/"cl1756_strike_projection/results.json.gz")["rows"]
    for a,b in zip(d["rows"],previous[72:],strict=True):
        assert (a["seed"],a["panel"]) == (b["seed"],b["panel"])
        for i,kind in ((0,"active"),(3,"fixed")):
            assert a["pitch"][i] == b[kind]["pitch"][0]
            assert np.asarray(a["phases"])[:,i].tolist() == np.asarray(b[kind]["phases"])[:,0].tolist()
        h = np.asarray(a["contacts"])
        np.testing.assert_allclose(h[2,:,0,6]-h[0,:,0,6],2*study.DELTA)
        np.testing.assert_allclose(screen.taps(h)["returned"],a["returned"])
    summary = screen.summary(d["rows"])
    np.testing.assert_array_equal(summary["n"]["total"],[107,99,101,106,100,100])
    assert summary["shared"]==62 and summary["shared_third"]==51
    assert summary["n_floor"]["vs_fixed"]["delta"][0]==6


def test_new_roster_is_disjoint_and_balanced():
    assert sha256(trial.PLAN.read_bytes()).hexdigest()==trial.LOCK
    earlier = {r["seed"] for r in load(screen.OUT)["rows"]}
    new = set(range(trial.FIRST,trial.FIRST+2*trial.SERIES))
    assert not earlier.intersection(new)
    for j in (0,1):
        values = [trial.profile(j*trial.SERIES+i)[4] for i in range(trial.SERIES)]
        assert values.count(.62)==values.count(.78)==10 and values[-2:]==[None,None]
        for i in range(trial.SERIES):
            arm = np.asarray(trial.curves(j*trial.SERIES+i))
            assert arm.shape==(2,3,9)
            np.testing.assert_array_equal(arm[:,:,-1],np.ones((2,3)))


def test_omission_penalty_includes_every_displaced_power():
    rows = [dict(prior=dict(hits=a),frozen=dict(hits=b)) for a,b in [(4,1),(2,1),(0,2)]]
    for j,row in enumerate(rows):
        row["seed"] = j
    s = replay.compare(rows,"hits")
    assert s["gained"]==4 and s["lost"]==2 and s["displaced"]==1 and s["omit"]==-1


def test_both_camera_histories_and_observer_grades():
    d = json.loads(replay.OUT.read_bytes())
    check_sources(d)
    records = [load(file) for file in replay.FILES]
    for record in records:
        check_sources(record)
    rows = [r for batch in records for r in batch["rows"]]
    assert [r["seed"] for r in rows]==list(range(177001,177045))
    for j,r in enumerate(rows):
        group,i = divmod(j,trial.SERIES)
        assert r["level"]==trial.profile(j)[4]
        streams = []
        for role in trial.MODES:
            root = study.ROOT/f"arm-{group}"
            check_sources(json.loads((root/f"cost-{role}-{i}.json").read_bytes()))
            item, = load(root/f"{role}-{i}.json.gz")
            assert item["seed"]==r["seed"]
            streams.append(item)
            if r["level"] is None:
                assert not any(a["started"] for a in item["trace"])
                continue
            u = r[role]
            assert u["hits"]==u["velocity"][1]==u["clock"][6]
            assert u["high"]==u["strong_velocity"][1]==u["strong_clock"][6]
            assert not u["excess"]
        a,b = streams
        assert a["prefix"]==b["prefix"] and a["local_body"]==b["local_body"]
        if r["level"] is not None:
            assert r["frozen"]["model_change"]==0.
            for left,right in zip(a["trace"],b["trace"],strict=True):
                for k in ("obs","encoder","measured"):
                    assert left[k]==right[k]
                if left["issued"]!=right["issued"]:
                    assert left["i"]==r["first"]
                    break
            else:
                assert r["first"] is None
    offers = [r for r in rows if r["level"] is not None]
    assert len(offers)==40 and d["holds"]==[0,0]
    got = json.loads(json.dumps(replay.summary(offers),default=lambda a:a.tolist()))
    assert got==d["stats"]["all"]
    assert d["passed"]==(got["velocity"]["omit"]>=2 and
                         all(got[k]["delta"]>=0 for k in replay.SCORES))


def test_all_dropped_wins_are_visible_in_the_first_missing_gate_plot():
    from scripts.continual import bounce_alternative_plot as plot
    rows = load(screen.OUT)["rows"]
    pairs = list(plot.displacements(rows))
    assert sum(a-b for _,a,b,_,_ in pairs)==10
    assert len(pairs)==5 and all(c[1]>=.078 for *_,c in pairs)
    assert plot.chart(rows)==(study.ROOT/"losses.svg").read_text()


def test_crossed_reissue_distinguishes_history_from_arm_updates():
    from scripts.continual import bounce_alternative_cross as cross
    x = np.array([[2,3,2,1],[1,0,1,1]])
    assert cross.effects(x)["pairs"]["active_history"]["reversed"]==1
    assert cross.effects(x)["pairs"]["frozen_history"]["changed"]==0
    d = load(cross.OUT)
    check_sources(d)
    assert len(d["rows"])==40
    source = json.loads(replay.OUT.read_bytes())["stats"]["all"]
    for name in replay.SCORES:
        results = np.array([r[name] for r in d["rows"]])
        effects = cross.effects(results)
        assert effects["pairs"]==d["stats"][name]["pairs"]
        np.testing.assert_array_equal(results[:,[0,3]].sum(0),source[name]["total"])
