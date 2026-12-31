"""CL1992 public boundary, adverse observations and transfer checks."""
import ast
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import edge_return as motor, edge_return_session as session
from scripts.continual import edge_return_shift as shift, edge_return_evidence as guard
from scripts.continual import edge_return_live as live, edge_return_panels as setup
from scripts.continual import field_receipts as data, field_rates


@pytest.mark.parametrize("module",[session,motor,shift,guard,guard.public])
def test_public_imports(module):
    allowed = {"numpy","isfinite","replace","field_session","field_rates","speed_curve",
               "edge_return","edge_return_shift","edge_return_guard","ready_orientation"}
    for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
        if isinstance(node,(ast.ImportFrom,ast.Import)):
            assert getattr(node,"module",None) in (None,"math","dataclasses")
            assert set(n.name for n in node.names)<=allowed


def test_measured_displacement_required():
    t = np.arange(28)/30.
    local = t-.21
    y = .022+np.where(local<0,-1.9*local,1.1*local)-4.905*local**2
    a = guard.public.speed_curve.turns(t[None],y[None],np.zeros_like(t)[None])[0]
    record = guard.public.speed_curve.Reading(tuple(map(tuple,a.tolist())),None,(1.,2.,3.),28)
    result = guard.filter_record(record,np.column_stack([t,y,np.zeros_like(y)]))
    assert result is not None and result.arcs[0][2]>.9
    assert guard.filter_record(record,np.column_stack([t,.1*t,y])) is None
    assert guard.filter_record(record,np.column_stack([t,np.ones_like(y),y])) is None
    assert guard.filter_record(None,[]) is None
    assert not guard.enough(t[::-1],y[::-1],.21)
    y[2] = np.nan
    assert not guard.enough(t,y,.21)


def test_adverse_archive():
    report = live.records.bank.read(live.ROOT/"evidence.json.gz")
    assert report["counts"]==[[[0,0],[1,374]],[[2,0],[6,359]]]
    trials = report["old"]+report["new"]+report["extra"]
    assert sum(x["n"] for x in trials)==13824
    assert not sum(x["kept"] for x in trials)


def test_stationary_image_horizontal_motion():
    screen = session.Screen()
    first = data.Frame(.01,.012,(315.,300.),(318.,138.,20.),None,None,None,False,None)
    moved = replace(first,stamp=.043,processed=.046,face=(325.,298.))
    blade = (315.,300.,76.)
    screen.read((first,),blade,first.stamp,.020)
    q,fresh = screen.read((moved,),blade,moved.stamp,.050)
    assert fresh and screen.fresh
    assert q.side_speed<0. and screen.speed==0.
    screen.read((),blade,None,.085)
    assert not screen.fresh


def test_missing_and_future_image():
    model = live.prior.player("curve")
    a = session.Session(model.weights(),shift.initialize(),model.estimate().values())
    b = data.Observation(.0,None,(0.,)*5,(0.,)*5,None,None,(320.,300.,84.),(),
                         False,False,True)
    assert not a.initial(b).present
    a.empty = type("Later",(),{"stamp":-.02,"processed":.01})
    assert not a.initial(b).present
    with pytest.raises(ValueError):
        session.Session(model.weights(),shift.initialize(),np.full(4,np.nan))


@pytest.mark.parametrize("kind",motor.TYPES)
def test_bounded_rates(kind):
    rng = np.random.default_rng(199244)
    n = 8
    q = ref = rate = np.zeros((n,3))
    frame = motor.Frame(n,kind)
    neutral = motor.Frame(n,kind)
    w = live.prior.player("curve").weights()
    for _ in range(96):
        args = (w,ref,rate,q,rng.normal(0,4,q.shape),rng.uniform(.02,.2,n),
                rng.normal(0.,1.5,n))
        on = np.ones(n,dtype=bool)
        plain = neutral.rates(*args,np.zeros_like(ref),on)
        np.testing.assert_array_equal(plain,field_rates.rates(*args))
        du = frame.rates(*args,rng.normal(0,48,ref.shape),on)
        assert np.max(abs(du-rate))<=4. and np.max(abs(du))<=8.
        assert (du==np.rint(du)).all()
        rate = du
        q,ref = ref,ref+rate
        assert np.max(abs(ref))<=34.
        assert np.max(abs(frame.center))<=29.+1.e-7


def test_altered_receipt():
    model = live.prior.player("curve")
    a = session.Session(model.weights(),shift.initialize(),model.estimate().values())
    a.orientation = session.angle.Reading(.040,.007,True)
    a.pre_write = np.zeros(5)
    a.when = 0.
    a.rate = np.zeros(3)
    cue = session.base.Cue(.0,.11,1.,.033,.02,.03)
    want = a.infer(*[np.zeros(3) for _ in range(4)],cue)
    rejected = np.zeros(5)
    rejected[1:4] = np.where(want!=0.,0.,1.)*session.base.TICK
    a.accept(data.Receipt(tuple(rejected),.01,True,False,False,False,True))
    assert a.pending is None
    assert not a.frame.center.any()
    np.testing.assert_array_equal(a.rate,rejected[1:4]/session.base.TICK)


def test_balanced_practice():
    x,y = [dict(np.load(live.pilot.train.archive(mode))) for mode in ("all","tilt")]
    for key in ("seed","shots","epochs","size","init"):
        np.testing.assert_array_equal(x[key],y[key])
    assert not np.array_equal(x["gains"],y["gains"])
    for name in ("guard","evidence","practice","pilot"):
        record = live.records.bank.read(live.ROOT/f"{name}.json.gz")
        for p,h in record["pins"].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==h


def test_inverted_view():
    params,cue = live.pilot.parameters("static")
    x,y = live.pilot.parameters("wrong_static")
    assert y==cue=="tilt"
    dots = np.array([[.3,0.,0.]])
    s = np.array([[.72,.03,.7,.9]])
    np.testing.assert_allclose(shift.target(params,-dots,s),shift.target(x,dots,s))


def test_unsealed_separate_histories():
    used = set()
    for name in ("steady","pressure","switch","earlier"):
        for w in setup.roster(name):
            assert not used.intersection(w.seeds)
            used.update(w.seeds)
            assert all(not 91000000<=k<=91099999 for k in w.seeds)
            assert np.isfinite(w.p).all()
    assert all(set(w.seeds)<=used for w in setup.roster("images"))


def test_public_reissue_and_receipt_stream():
    item = live.records.load("pilot")[0]
    p,seed,changed = item["params"][0],item["seed"],item["changed"]
    model = live.prior.player("curve")
    gains,cues = live.pilot.parameters("sense")
    empty = live.render.empty(p,seed,seed,changed)
    agent = session.Session(model.weights(),gains,model.estimate().values(),empty=empty)
    agent.vision = live.replay.Optics("paired")
    camera = live.replay.Delivery(live.replay.view(seed,seed,changed,"paired"),agent.vision)
    row,history,_ = live.s.run(p,agent,camera,details=True)
    replay = live.trial(model.weights(),gains,model.estimate().values(),cues,empty,0.,p,seed,
                        seed,changed,"paired")
    assert replay["command"]==row["command"]
    assert replay["orientation"]["present"] and replay["max_shift"]>0.
    trace = guard.Trace()
    for args in history:
        trace.observe(*args)
    assert live.records.bank.pack(trace.reading())==replay["supported"]
    model.update(trace.reading())
    assert live.prior.restore(model).save()==model.save()


def test_unchanged_law_with_no_cue():
    entry = live.records.load("pilot")[0]
    p,seed,changed = entry["params"][0],entry["seed"],entry["changed"]
    model = live.prior.player("curve")
    expected = live.prior.trial(model.weights(),p,seed,seed,changed,"paired")
    gains,_ = live.pilot.parameters("sense")
    record = live.trial(model.weights(),gains,model.estimate().values(),"none",None,
                        0.,p,seed,seed,changed,"paired")
    for key in ("command","measured","issued","coast","hits","power"):
        assert record[key]==expected[key]
    assert record["max_shift"]==0.
    assert not record["orientation"]["present"]
    assert record["raw"]==expected["reading"]


def test_shift_survives_only_available_pitch_motion():
    m = motor.Frame(1,"follow")
    ref = np.full((1,3),34.)
    w = np.zeros((3,12))
    w[:,0] = 20.
    du = m.rates(w,ref,ref*0.,ref,ref*0.,np.array([.02]),np.zeros(1),
                 np.full((1,3),12.),np.array([True]))
    assert not du.any()
    assert not m.center.any() and not m.last.any()


def verify_pins(record):
    for name,h in record["pins"].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==h


@pytest.mark.parametrize("panel",["steady","earlier","pressure","switch","images"])
def test_frozen_replays(panel):
    from scripts.continual import edge_return_report as report
    load = lambda suffix:report.compare.read(live.ROOT/f"{panel}{suffix}.json.gz")
    records,analysis,locations = load(""),load("-report"),load("-crossings")
    for result in (records,analysis,locations):
        verify_pins(result)
    expected = [live.prior.old.meta(w) for w in setup.roster(panel)]
    assert records["worlds"]==json.loads(json.dumps(expected))
    assert set(records["games"])==set(report.score.STUDIES[panel])
    metrics = analysis["scores"]["all"]["metrics"]
    for key,runs in records["games"].items():
        power = report.compare.tally(runs)
        assert metrics[key]["powers"]==power.sum()
        assert metrics[key]["n"]==power.size
        if key in locations["roles"]:
            assert [r["power"] for r in locations["roles"][key]]==power.flatten().tolist()
        for rows in runs:
            assert rows[0]["before"]["count"]==0
            for a,b in zip(rows,rows[1:]):
                assert a["after"]==b["before"]
            for row in rows:
                live.replay.verify(row)
                if key in ("freeze","broad"):
                    assert row["after"]["count"]==0
                if row["reading"] is None:
                    assert row["after"]==row["before"]
    if panel=="earlier":
        report.score.earlier(records["worlds"],records["games"])
        x = locations["results"]["fitted"]["comparisons"]["curve"]
        assert x["missing"]["n"]==42
        assert x["retained"]["n"]==48
    if "freeze" in records["games"]:
        for x,y in zip(records["games"]["sense"],records["games"]["freeze"],strict=True):
            assert x[0]["command"]==y[0]["command"]


def test_roll_and_summary():
    from scripts.continual import edge_return_roll as roll
    archive = live.records.bank.read(live.ROOT/"roll.json.gz")
    verify_pins(archive)
    np.testing.assert_array_equal(archive["bias_deg"],roll.allocation())
    for game in archive["records"]:
        assert game[0]["before"]["count"]==0
        for x in game:
            live.replay.verify(x)
    result = json.loads((live.ROOT/"summary.json").read_text())
    verify_pins(result)
    assert abs(sum(result["cpu"].values())-result["total_cpu"])<1.e-6
    case = result["results"]["steady"]["fitted"]["sense"]
    assert case["n"]==420
    assert result["results"]["steady"]["all"]["sense"]["n"]==600
    assert result["results"]["pressure"]["all"]["sense"]["n"]==360
