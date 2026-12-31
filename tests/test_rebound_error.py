import ast
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import rebound_error as m, rebound_error_active as active
from scripts.continual import rebound_error_score as s, rebound_error_report as r
from scripts.continual import rebound_error_transfer as transfer, rebound_error_active_fit as fit


@pytest.mark.parametrize("module",[m,active])
def test_public_imports(module):
    tree = ast.parse(Path(module.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            assert getattr(node,"module",None) in (None,"dataclasses")
            assert {x.name for x in node.names}<={"dataclass","numpy","field_rates","rebound_error"}


def sample(n=2):
    a = np.array([115,70,26,58,77,94,100,94,82,63,28,55,64,77,81,74,55,30,40,46])/1e3
    gap = np.tile(a,(n,1))
    vel = np.diff(gap,axis=1,prepend=.15)*30.
    ref = np.zeros((n,m.WINDOW,3))
    ref[:,2:9] = 8.
    ref[:,12:] = -5.
    q = np.roll(ref,2,axis=1)
    q[:,:2] = 0.
    return ref,q,gap,vel


def test_observed_peaks_and_no_invented_return():
    ref,q,gap,vel = sample()
    gap[1] = .026
    vel[1] = 0.
    x,seen,rise,_,y,valid,second,low = active.summarize(ref,q,gap,vel,True)
    assert seen.tolist()==valid.tolist()==[True,False]
    assert rise[0]==pytest.approx(.074)
    assert second[0]==pytest.approx(.053) and low[0]==10
    assert y[0,0]==pytest.approx(.12)
    assert np.isfinite(x).all()
    gap[0,11:] = .026
    vel[0,11:] = 0.
    assert not active.active(ref,q,gap,vel)[1].any()


def test_timing_estimate_changes_with_response():
    ref,q,*_ = sample()
    q[0] = ref[0]
    timing = m.response(ref[:,:15],q[:,:15])
    assert timing.shape==(2,3,4)
    assert np.all(timing[0,:,0]>timing[1,:,0])
    assert np.all(timing[0,:,1]<timing[1,:,1])
    assert not m.response(np.zeros_like(ref),q).any()


def exchanges():
    ref,q,h,v = sample(1)
    for i in range(m.WINDOW):
        counts = lambda x:tuple(np.r_[0.,x,0.]*m.TICK)
        t = i/30.
        obs = SimpleNamespace(time=t,q=counts(q[0,i]),ref=counts(ref[0,i]),hold=False,
                              resumed=False,valid=True)
        receipt = SimpleNamespace(issued=counts(ref[0,min(i+1,m.WINDOW-1)]),hold=False,
                                  resumed=False,valid=True,ack=t+.02)
        cue = SimpleNamespace(stamp=t-.04,height=h[0,i],speed=v[0,i])
        req = SimpleNamespace(enabled=True,ended=False,cue=cue,change=(0.,)*5)
        yield obs,req,receipt


def test_observe_actual_receipts_and_only_completed_window():
    trace = m.Trace(normalized=True)
    for obs,req,receipt in exchanges():
        assert trace.finish() is None
        trace.observe(obs,req,receipt)
    evidence = trace.finish()
    assert evidence.samples==m.WINDOW and evidence.rise==pytest.approx(.074)
    ref,q,gap,vel = sample(1)
    x,_,_,impulse = m.encode(ref,q,gap,vel,normalized=True)
    np.testing.assert_array_equal(evidence.impulse,impulse[0])
    np.testing.assert_array_equal(evidence.error,x[0])
    assert active.measurement(trace)["rise"]==pytest.approx(.053)


@pytest.mark.parametrize("problem",["hold","ack","changed","missing","future","stale","bad","resumed"])
def test_block_invalid_attempt(problem):
    trace = m.Trace(normalized=True)
    for i,(o,p,r0) in enumerate(exchanges()):
        if i==8:
            if problem=="hold":
                o.hold = True
            elif problem=="ack":
                r0.ack += .06
            elif problem=="changed":
                r0.issued = (0.,)*5 if np.any(r0.issued) else (m.TICK,)*5
            elif problem=="missing":
                p.cue = None
            elif problem=="future":
                p.cue.stamp += .2
            elif problem=="bad":
                p.cue.speed = np.nan
            elif problem=="resumed":
                r0.resumed = True
        if problem=="stale":
            p.cue.stamp = -.1
        trace.observe(o,p,r0)
    assert trace.finish() is None and active.measurement(trace) is None


def test_checkpoint_and_missing_observations():
    a = s.init("carry")
    before = a.weights()
    e = m.Feedback((1.,-.3,.6),.04,(),19)
    a.update(None)
    assert a.count==0
    a.update(e)
    assert not np.array_equal(before,a.weights())
    b = s.init("carry")
    b.restore(json.loads(json.dumps(a.save())))
    np.testing.assert_array_equal(a.weights(),b.weights())
    b.update(None)
    assert a.save()==b.save()
    b.update(replace(e,error=(-1.,-.2,.9)))
    np.testing.assert_allclose(b.state,[-.2,-.24,.78])
    assert a.count==1 and b.count==2
    with pytest.raises(ValueError):
        a.restore(dict(b.save(),count=-1))
    with pytest.raises(ValueError):
        a.restore(dict(a.save(),state=[0.,0.,np.nan]))
    with pytest.raises(ValueError):
        a.update(replace(e,error=(np.inf,0.,0.)))


def test_ablations_are_distinct():
    keys = ("carry","wrong","flip_height","flip_lag","body","optics","zero","first","last","reset")
    all_modes = {k:s.init(k) for k in keys}
    for learner in all_modes.values():
        np.testing.assert_array_equal(learner.weights(),all_modes["reset"].weights())
    e = m.Feedback((.8,-.2,.4),.08,(),19)
    for learner in all_modes.values():
        learner.update(e)
    assert all_modes["reset"].count==0
    for key,y in dict(carry=e.error,wrong=(-.8,.2,-.4),flip_height=(-.8,-.2,.4),
                      flip_lag=(.8,.2,-.4),body=(0.,-.2,.4),optics=(.8,0.,0.),
                      zero=(0.,0.,0.)).items():
        np.testing.assert_array_equal(all_modes[key].state,y)
    for learner in all_modes.values():
        learner.update(replace(e,error=(0.,)*3))
    assert all_modes["first"].count==1 and all_modes["last"].count==2
    assert not all_modes["last"].state.any()
    np.testing.assert_allclose(all_modes["carry"].state,.4*np.array(e.error))


def test_second_rise_missing_and_restore():
    old = s.init("carry")
    new = s.init("joint")
    e = m.Feedback((.4,-.6,.3),.06,(),18)
    old.update(e)
    new.observe(e,None)
    np.testing.assert_array_equal(old.weights(),new.weights())
    new.observe(e,(-.5,.7))
    assert new.seen==1
    assert not np.array_equal(old.weights(),new.weights())
    copy = s.init("joint")
    copy.restore(json.loads(json.dumps(new.save())))
    np.testing.assert_array_equal(new.weights(),copy.weights())
    with pytest.raises(ValueError):
        copy.restore(dict(copy.save(),seen=3))


def test_population_and_public_callbacks_agree():
    rng = np.random.default_rng(196845)
    base = s.init("joint")
    bulk = None
    single = [s.init("joint") for _ in range(20)]
    for _ in range(4):
        feedback = rng.uniform(-1.,1.,(len(single),3))
        usable = rng.random(len(single))>.25
        second = rng.uniform(-1.,1.,(len(single),2))
        seen = usable & (rng.random(len(single))>.25)
        bulk = fit.update(bulk,(feedback,usable,second,seen))
        w = fit.controls(base.prior,base.change,base.gain,bulk,"carry")
        for i,actor in enumerate(single):
            actor.observe(m.Feedback(tuple(feedback[i]),.05,(),18) if usable[i] else None,
                          second[i] if seen[i] else None)
            np.testing.assert_allclose(w[i],actor.weights(),rtol=1.e-13,atol=1.e-13)


def test_shuffle_only_after_offer_and_among_visible():
    batch = [{"shuffled":{"evidence":x}} for x in (None,{},None,{},None,{})]
    assert s.donors(batch)=={1:5,3:1,5:3}
    assert s.donors(batch[:2])=={}


def test_same_pilot_after_independent_issuance():
    pilot = r.read(s.ROOT/"proxy7.json.gz")
    world = s.panel.pilot(0)
    actor = s.init("carry")
    for j,prior in enumerate(pilot["games"]["carry"][0]):
        result = transfer.trial(actor.weights(),world.p[j],world.seeds[j],world.scenes[j],
                                normalized=True,changed=world.shifted[j])
        transfer.verify(result)
        assert prior["before"]==actor.save()
        for key in ("command","power","coast","strict","measured","issued","hits"):
            assert prior[key]==result[key]
        actor = transfer.update(actor,result)
        assert prior["after"]==actor.save()


@pytest.mark.parametrize("panel",["steady","change","images","prior"])
def test_transfer_archive(panel):
    archive = r.read(s.ROOT/f"{panel}.json.gz")
    assert archive["pins"]==s.pins()
    assert [json.loads(json.dumps(s.meta(w))) for w in s.panel.roster(panel)]==archive["worlds"]
    full = archive["games"]["carry"]
    for key,games in archive["games"].items():
        assert s.summarize(games,s.panel.roster(panel))==archive["summary"][key]
        for i,game in enumerate(games):
            for j,row in enumerate(game):
                transfer.verify(row)
                assert row["start"]==full[i][j]["start"]
                assert row["before"]==(game[j-1]["after"] if j else s.prior(s.init(key))[1])
                if key!="shuffled":
                    assert row["source"]==i
                if j==0 and key not in ("desk","quick","fixed"):
                    assert row["command"]==full[i][j]["command"]
    if panel=="prior":
        assert r.earlier(archive)==dict(context=333,reset=213,quick=334,desk=111)


def test_reissue_changed_prefix_with_alternate_memory():
    archive = r.read(s.ROOT/"steady.json.gz")
    world = s.panel.steady(1)
    modes = ("carry","wrong","body","reset")
    records,_ = s.run([world],"paired",modes)
    for key in modes:
        earlier = archive["games"][key][1]
        for new,old in zip(records[key][0],earlier,strict=True):
            for field in ("before","after","command","power","hits","coast","weights","strict"):
                assert old[field]==new[field]


def test_manifest_and_control_budget():
    report = json.loads((s.ROOT/"report.json").read_text())
    for path,digest in report["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest
    for names in (("carry-196805","fixed-196805","body-196805"),
                  ("active-carry-196807","active-constant-196807")):
        setups = [s.archive(s.ROOT/f"{name}.npz") for name in names]
        for x in setups:
            assert len(x["history"])==180
            for k in ("seed","count","steps","sigma","population","prior"):
                np.testing.assert_array_equal(x[k],setups[0][k])


def test_motion_excess_distinguishes_settling_from_travel():
    from scripts.continual import rebound_motion as motion
    x = np.array([[1.,1.,1.,1.],[1.,2.,3.,4.],[1.,3.,2.,1.],[2.,0.,2.,4.]])
    h = motion.held(x[...,None])
    np.testing.assert_array_equal(h["path"][:,0],[0.,3.,4.,6.])
    np.testing.assert_array_equal(h["excess"][:,0],[0.,0.,2.,2.])
    np.testing.assert_array_equal(h["shift"],[0.,3.,0.,2.])


def test_motion_recovered_and_reported():
    from scripts.continual import rebound_motion as motion
    out = json.loads((s.ROOT/"motion.json").read_text())
    for path,digest in out["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest
    archive = r.read(s.ROOT/"images.json.gz")
    assert motion.diagnostic(archive)==out["scores"]["images"]
    for p in out["scores"].values():
        for role,metric in p["all"]["metrics"].items():
            if not metric["early"]:
                continue
            for axis in (0,4):
                assert not any(metric["issued"][axis])
                assert not any(metric["measured"][axis])
            assert sum(q["active"] for q in p["endpoints"][role].values())==metric["active"]


def test_history_plot_matches_steady_archive():
    from scripts.continual import rebound_summary as graph
    from xml.etree import ElementTree
    records = r.read(s.ROOT/"steady.json.gz")
    a,b = graph.changes(records)
    assert a.shape==b.shape==(8,13)
    totals = records["summary"]
    assert a.sum()==totals["carry"]["all"]["powers"]-totals["reset"]["all"]["powers"]
    assert b.sum()==totals["carry"]["all"]["runs"][2]-totals["reset"]["all"]["runs"][2]
    data = (s.ROOT/"histories.svg").read_text()
    assert data==graph.render(records)
    assert ElementTree.fromstring(data).tag.endswith("svg")
