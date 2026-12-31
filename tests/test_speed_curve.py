"""Regression and public-boundary checks for CL1981."""
import ast
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import speed_curve as visual, speed_curve_memory as m
from scripts.continual import speed_curve_experiment as live, speed_curve_practice as fit
from scripts.continual import speed_curve_score as score, speed_curve_report as report


@pytest.mark.parametrize("module",[m,visual])
def test_actor_imports(module):
    tree = ast.parse(Path(module.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            assert getattr(node,"module",None) in (None,"dataclasses")
            assert {x.name for x in node.names}<={"numpy","dataclass","rebound_error","field_rates","speed_curve"}


def optical_data():
    time = np.arange(visual.READS)/30.
    t = time-.207
    approach = np.array([1.92,1.35,1.85])[:,None]
    ratio = np.array([.61,.73,.55])[:,None]
    speed = np.array([.13,-.05,.25])[:,None]
    face = .020+speed*t
    y = face+.022+np.where(t<0,-approach*t,approach*ratio*t)-4.905*t*t
    return np.tile(time,(3,1)),y,face,approach,ratio,speed


def test_public_ballistic_intersection():
    t,y,z,v,e,s = optical_data()
    a = visual.turns(t,y,z)
    np.testing.assert_allclose(a[:,0,0],v[:,0],atol=1.e-10)
    np.testing.assert_allclose(a[:,0,1],e[:,0],atol=1.e-10)
    np.testing.assert_allclose(a[:,0,3],.207,atol=1.e-10)
    np.testing.assert_allclose(a[:,0,4],s[:,0],atol=1.e-10)
    assert (a[:,0,2]>.90).all()
    assert not a[:,1:].any()
    b = visual.turns(t+2.,y+1.,z+1.)
    np.testing.assert_allclose(a[:,0,:3],b[:,0,:3],atol=1.e-10)


def test_absent_and_repeated_observations():
    t,y,z,*_ = optical_data()
    assert not visual.turns(t,y,z,np.zeros_like(t,dtype=bool)).any()
    assert not visual.turns(t,np.full_like(y,.12),np.zeros_like(z)).any()
    assert not visual.turns(t*0.,y,z).any()
    with pytest.raises(ValueError):
        visual.turns(t[:,:3],y,z)


def record(p=1.,d=.085):
    a = np.zeros((3,6))
    a[0] = [1.9,.55-.003,p,.2,0.,1.0]
    a[1] = [1.3,.55+d+.009,p,.4,.1,.9]
    return visual.Reading(tuple(map(tuple,a.tolist())),None,(.12,.25,.21),26)


def test_every_valid_measurement_and_confidence():
    a = live.player("curve")
    prior = a.weights()
    assert a.estimate().trust==0
    a.update(None)
    a.update(record(.07))
    initial = a.estimate()
    assert 0.<initial.trust<.5 and a.count==1
    assert not np.array_equal(prior,a.weights())
    a.update(record(.85))
    assert a.estimate().trust>.9 and a.count==2
    assert not np.array_equal(a.weights(),prior)
    old = a.save()
    a.update(None)
    assert old==a.save()
    assert live.restore(a).save()==a.save()
    with pytest.raises(ValueError):
        a.restore(dict(old,count=-1))
    with pytest.raises(ValueError):
        a.restore(dict(old,information=[[1,1],[1,-2]]))
    with pytest.raises(ValueError):
        a.restore(dict(old,kind="flat"))


def test_curve_and_suppression():
    players = {key:live.player(key) for key in ("curve","flat","reverse","wrong","raw","first","last")}
    for a in players.values():
        a.update(record())
    y = {k:v.estimate() for k,v in players.items()}
    assert y["curve"].ratio(1.3)>y["curve"].ratio(1.9)
    assert y["flat"].ratio(1.3)==y["flat"].ratio(1.9)
    assert y["reverse"].slope==-y["curve"].slope
    assert y["wrong"].timing==-y["curve"].timing
    assert y["raw"].trust==1. and y["curve"].trust<1.
    for a in players.values():
        a.update(record(d=0.))
    assert players["first"].estimate()==y["curve"]
    single = live.player("curve")
    single.update(record(d=0.))
    assert single.estimate()==players["last"].estimate()


def test_malformed_optical_evidence():
    actor = live.player("curve")
    with pytest.raises(ValueError):
        actor.update(record(np.nan))
    with pytest.raises(ValueError):
        actor.update(record(1.2))
    assert actor.count==0


@pytest.mark.parametrize("key",["curve","flat","refit","constant","start","reverse","raw","wrong"])
def test_direct_rate_training_matches_public_reissue(key):
    data = fit.bank.read(fit.bank.PILOT)["rows"][:20]
    expected = score.development.table(data,key,live.DEFAULT)
    for row,w in zip(data,expected,strict=True):
        actor = live.player(key)
        actor.update(fit.read_public(row))
        np.testing.assert_allclose(w,actor.weights(),atol=1.e-12,rtol=1.e-12)


def test_training_peaks_match_exact_reissued_contacts():
    rows = fit.bank.read(fit.bank.PILOT)["rows"][:20]
    drops = fit.offers(rows,198133)
    w = live.player("reset").weights()
    _,(dense,cmd,active,*_) = fit.train.play(drops,w,trace=True)
    result = fit.grade(dense,cmd,active)
    for i,states in enumerate(dense):
        through = np.flatnonzero(active[i])[-1]+1
        hits = fit.c.contacts(states[:through])
        assert fit.audit.sequence(hits)==result[i,0]
        assert fit.audit.sequence(hits,.05)==result[i,1]


def test_pilot_camera_reads_and_restart():
    rows = fit.bank.read(fit.bank.PILOT)["rows"]
    for item in rows[:3]:
        u = live.player("curve")
        result = live.trial(u.weights(),np.array(item["params"][0]),item["seed"],item["seed"],
                            item["changed"],"paired")
        assert result["power"]==item["reference"]
        assert json.loads(json.dumps(result["reading"]))==item["reading"]
        restored = live.advance(u,result)
        assert restored.save()==u.save()


def test_equal_practice_and_pins():
    paths = [fit.bank.PILOT,fit.bank.PRACTICE]
    for path in paths:
        for k,v in fit.bank.read(path)["pins"].items():
            assert sha256(Path(k).read_bytes()).hexdigest()==v
    models = [live.file(name,live.DEFAULT) for name in ("curve","flat","constant")]
    for model in models:
        assert len(model["history"])==105
        for k in ("seed","cases","size","sigma","prior"):
            np.testing.assert_array_equal(model[k],models[0][k])


@pytest.mark.parametrize("panel",list(score.MODES))
def test_results(panel):
    data = report.compare.read(score.ROOT/f"{panel}.json.gz")
    assert data["pins"]==score.inputs()
    worlds = score.design.panel(panel)
    assert json.loads(json.dumps(list(map(live.old.meta,worlds))))==data["worlds"]
    assert list(data["games"])==list(score.MODES[panel])
    first = data["games"]["curve"]
    for key,games in data["games"].items():
        assert score.summary(games,worlds)==data["summary"][key]
        for i,game in enumerate(games):
            for j,row in enumerate(game):
                live.old.replay.verify(row)
                if j==0:
                    assert row["before"]==live.player(key).save()
                else:
                    assert row["before"]==game[j-1]["after"]
                assert row["start"]==first[i][j]["start"]
                if key!="shuffled":
                    assert row["source"]==i
                if j==0 and key not in ("desk","quick","constant"):
                    assert row["command"]==first[i][j]["command"]


def test_independent_release_history():
    earlier = report.compare.read(score.ROOT/"steady.json.gz")
    names = ("curve","reset","carry","refit","reverse")
    fresh,_ = live.play([score.design.steady(2)],names,verbose=False)
    for key in names:
        for new,old in zip(fresh[key][0],earlier["games"][key][2],strict=True):
            for field in ("weights","command","hits","coast","issued","measured","before","after","power","strict"):
                assert old[field]==new[field]


def test_speed_prediction_and_tail_report():
    r = json.loads((score.ROOT/"report.json").read_text())
    for k,digest in r["pins"].items():
        assert sha256(Path(k).read_bytes()).hexdigest()==digest
    panel = report.compare.read(score.ROOT/"images.json.gz")
    expected = json.loads((score.ROOT/"motion.json").read_text())
    assert json.loads(json.dumps(report.movement(panel)))==expected["images"]
    estimates = report.calibration([x for v in panel["games"]["curve"] for x in v])
    assert r["scores"]["images"]["all"]["estimates"]==estimates


def test_stationary_mark_moving_face_counterexample():
    from scripts.continual import speed_curve_support as support
    t,y,z,*_ = optical_data()
    marks = np.full_like(y,.12)
    # A gravity fit alone can invent a visual turn. Keep this known failure.
    raw = visual.turns(t,marks,z)
    assert raw[0,0,2]>.5
    assert not support.supported(t[0],marks[0],raw[0,0,3])
    assert support.supported(t[0],y[0],visual.turns(t,y,z)[0,0,3])


def test_independent_visible_motion_check_pins():
    data = json.loads((score.ROOT/"support.json").read_text())
    for path,digest in data["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest
    first,second = data["positive"]
    assert sum(first[1])==375 and sum(second[1])==365
    assert all(row["guard"]<=row["raw"] for row in data["noise"])


def test_plot_uses_the_steady_comparison():
    from xml.etree import ElementTree
    from scripts.continual import speed_curve_chart as chart
    data = report.compare.read(score.ROOT/"steady.json.gz")
    pairs = chart.extract(data)
    for j,k in enumerate(("carry","curve")):
        assert sum(v["total"][j] for v in pairs.values())==data["summary"][k]["all"]["powers"]
        assert sum(v["triples"][j] for v in pairs.values())==data["summary"][k]["all"]["runs"][2]
    result = (score.ROOT/"estimates.svg").read_text()
    assert result==chart.render(data)
    assert ElementTree.fromstring(result).tag.endswith("svg")


def test_public_crosscheck_is_blind_to_contact_truth():
    data = report.compare.read(score.ROOT/"images.json.gz")
    rows = [r for game in data["games"]["curve"] for r in game]
    stripped = [{k:v for k,v in r.items() if k in ("before","estimate","reading")} for r in rows]
    assert report.public_errors(stripped)==report.public_errors(rows)


def test_missing_contact_and_projection():
    from scripts.continual import speed_curve_disk, speed_curve_loss
    data = json.loads((score.ROOT/"losses.json").read_text())
    for path,digest in data["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest
    for record in data["details"].values():
        assert speed_curve_loss.summarize(record["events"])==record["summary"]
        for e in record["events"]:
            a,b = e["at_last"],e["at_loss"]
            assert np.hypot(*a[:2])==pytest.approx(a[2])
            assert np.hypot(*b[:2])==pytest.approx(b[2])
            assert a[2]<=76.<b[2]
    assert speed_curve_disk.render(data)==(score.ROOT/"crossings.svg").read_text()


def test_incomplete_observation_contributes_conservatively():
    item = record()
    partial = visual.Reading(tuple(tuple(row) for row in np.zeros((3,6))),None,item.lag,7)
    actor = live.player("curve")
    actor.update(partial)
    assert .0<actor.estimate().trust<.2
    assert not actor.information.any()
    assert actor.count==1 and actor.estimate().timing!=0.
    actor.update(item)
    assert actor.estimate().trust>.9


def test_independent_image_reissue():
    import cv2
    cv2.setNumThreads(1)
    expected = report.compare.read(score.ROOT/"images.json.gz")
    world = score.design.panel("images")[0]
    actor = live.player("curve")
    for j in (0,1):
        row = live.trial(actor.weights(),world.p[j],world.seeds[j],world.scenes[j],world.shifted[j],"cross")
        archive = expected["games"]["curve"][0][j]
        for field in ("command","active","power","strict","hits","measured","coast"):
            assert archive[field]==row[field]
        assert archive["reading"]==json.loads(json.dumps(row["reading"]))
        actor = live.advance(actor,row)
        assert actor.save()==archive["after"]
