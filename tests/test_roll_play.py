"""CL2012. Public access, memory order, causal changes and full reissue."""
import ast
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.continual import roll_play as motor, roll_play_panel as panel
from scripts.continual import roll_play_score as score
from scripts.continual.descent_reference_pixels import Sample
from scripts.continual.field_session import Cue


@pytest.fixture(scope="module",autouse=True)
def single_thread():
    saved = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(saved)


def test_observer_dependencies():
    imports = set()
    for node in ast.walk(ast.parse(Path(motor.__file__).read_text())):
        if isinstance(node,ast.ImportFrom):
            imports.update([node.module] if node.module else [n.name for n in node.names])
        if isinstance(node,ast.Import):
            imports.update(n.name for n in node.names)
    assert imports=={"dataclasses","math","roll_desk","roll_return"}


def test_schedule_is_ordered_and_disjoint():
    seeds = set()
    for root,indices in ((panel.PILOT,(1,)),(panel.SEED,range(len(panel.FAMILY)))):
        for i in indices:
            drops = list(panel.schedule(root,i))
            assert len(drops)==6
            walls = [c[3] for _,_,c in drops]
            assert len(set(walls))==2 and walls.count(walls[3])==1
            assert all(c[4]==0. for _,_,c in drops[:-1])
            assert abs(np.rad2deg(drops[-1][2][4]))==pytest.approx(5.)
            roll = np.array([c[2].angle for _,_,c in drops])
            assert (roll[:-1]*roll[1:]<0).all()
            for _,seed,_ in drops:
                assert seed not in seeds and not 91000000<=seed<=91099999
                seeds.add(seed)
    assert len(seeds)==54


def test_source_digests():
    for entry in (panel.ROOT/"held.sha256",panel.old.ROOT/"held.sha256"):
        for line in entry.read_text().splitlines():
            digest,f = line.split("  ",1)
            if Path(f)==panel.ROOT/"pilot.json.gz":
                continue
            assert sha256(Path(f).read_bytes()).hexdigest()==digest


@pytest.mark.parametrize("mode",motor.MODES[1:])
def test_memory_forgets_only_as_specified(mode):
    bank = motor.Library(mode)
    rng = np.random.default_rng(190)
    a,b = [motor.optical.Features(rng.uniform([0.,0.],[590.,180.],(65,2)),
             rng.integers(0,256,(65,32),dtype=np.uint8)) for _ in range(2)]
    axis = motor.gravity.Axis(.040,.004)
    bank.remember(a,axis)
    bank.remember(b,None)
    bank.remember(b,replace(axis,roll=-.035))
    assert bank.recall(None)==(None,None)
    if mode in ("current","frozen"):
        assert not bank.lessons
        assert bank.recall(a)==bank.recall(b)==(None,None)
    else:
        latest,rank = bank.recall(b)
        assert latest.roll==pytest.approx(-.035)
        assert rank==0
        if mode=="latest":
            assert bank.recall(a)==(None,None)
        else:
            older,rank = bank.recall(a)
            assert rank==1 and older.roll==pytest.approx(.04)
            assert older.sigma>axis.sigma


def test_conflicting_view_can_be_replaced():
    normal = (0.,-1.,0.)
    fresh = motor.gravity.Axis(.045,.006)
    close = motor.gravity.Axis(.05,.015)
    axis,value = motor.revise(normal,fresh,close)
    assert fresh.roll<axis.roll<close.roll and value.present
    conflict = motor.gravity.Axis(-.060,.015)
    axis,value = motor.revise(normal,fresh,conflict)
    assert axis==fresh and value.tilt==pytest.approx(fresh.roll)
    assert 0.<motor.revise(normal,fresh,None)[1].tilt<value.tilt


def session(mode):
    actor,bank = panel.actor(mode)
    with np.load(panel.old.GAINS) as archive:
        return motor.Session(actor.weights(),archive["gains"],actor.estimate().values(),bank)


def arc():
    for k in range(-1,10):
        t = .18+.032*k
        u = t-.18
        y = 310.-4905.*u*(.256-u) if 0<=k<=8 else 260.
        x = 310.+u*60.+.055*(y-310.)
        yield Sample(t,t+.01,(x,y,20.),None)


def test_short_history_revises_once_only_on_delivery():
    rows = list(arc())
    actor = session("short")
    actor.clip.mark = SimpleNamespace(normal=(0.,-1.,0.),center=(323.,350.))
    actor.initial(None)
    z = np.zeros(3)
    cue = Cue(.10,.165,-.6,.033,.006,.05)
    actor.when = .105
    actor.infer(z,z,z,z,cue)
    assert actor.signal=="missing" and actor.refined is None
    for mark in rows[:-1]:
        actor.clip.rows.append(mark)
        actor.when = mark.read
        actor.infer(z,z,z,z,cue)
        assert actor.signal=="missing" and actor.refined is None
    actor.clip.rows.append(rows[-1])
    actor.when = rows[-1].read
    actor.infer(z,z,z,z,cue)
    first = actor.orientation
    assert actor.signal=="interior" and actor.refined==actor.when
    assert first.present and not actor.first.present
    actor.clip.rows.append(Sample(.7,.75,(100.,110.,20.),None))
    actor.when = .75
    actor.infer(z,z,z,z,cue)
    assert actor.orientation==first and actor.refined==rows[-1].read
    assert actor.finish().roll==pytest.approx(np.arctan(.055))


def test_recent_only_requires_decision_and_ignores_old_marks():
    actor = session("short")
    actor.clip.mark = SimpleNamespace(normal=(0.,-1.,0.),center=(323.,350.))
    actor.clip.rows = list(arc())
    assert actor.lesson()==(None,None)
    actor.decision = .15
    prior = actor.lesson()
    assert prior[1]=="interior"
    actor.clip.rows.insert(0,Sample(-.4,-.3,(0.,0.,0.),None))
    assert actor.lesson()==prior
    actor.decision = .5
    assert actor.lesson()==(None,None)


def test_shared_active_interval_preserves_joint_motion():
    u = np.zeros((8,5))
    u[2:6,2] = [2.,4.,6.,8.]
    u[6:,2] = [-3.,-4.]
    a = [dict(start=2,end=8,command=u.tolist())]
    b = [dict(start=2,end=6,command=u.tolist())]
    frames = [u[None],u[None]]
    window = score.common(a,b,frames)
    result = score.overlap(window,np.array([True]))
    reference = score.prior.AUDIT.motion(u[None,1:6])[0]
    assert result["common"][0]["reads"]==4
    np.testing.assert_allclose(result["common"][0]["measured"][0],reference)
    assert result["speed_matched"][3]["n"]==1
    assert result["speed_matched"][2]["n"]==0
    assert result["speed_matched"][3]["measured"][1][3]==0.


def test_recall_audit_rejects_changed_prior():
    rows = panel.load("pilot")["rows"]
    library = motor.Library("carry")
    for j,(p,seed,cfg) in enumerate(panel.schedule(panel.PILOT,1)):
        mark,view = score.empty(p,seed,cfg)
        v = rows[j]["arms"]["carry"]
        if j==4:
            assert v["slot"]==1
            with pytest.raises(AssertionError):
                score.verify_lens(library,mark,view,dict(v,slot=0))
            with pytest.raises(AssertionError):
                score.verify_lens(library,mark,view,dict(v,prior=asdict(motor.MISSING)))
        score.verify_lens(library,mark,view,v)


def test_one_lesson_and_responsive_transfer_match_pilot():
    rows = panel.load("pilot")["rows"]
    learner,library = panel.actor("carry")
    with np.load(panel.old.GAINS) as donor:
        gains = donor["gains"]
    for j,(p,seed,cfg) in enumerate(panel.schedule(panel.PILOT,1)):
        if j==2:
            break
        v = panel.trial("carry",learner,library,gains,p,seed,cfg)
        fresh = json.loads(json.dumps(v,default=lambda a:a.tolist()))
        old = rows[j]["arms"]["carry"]
        for current in (fresh,old):
            del current["decision_ms"]
        assert fresh==old


def test_full_archive():
    saved = json.loads((panel.ROOT/"summary.json").read_text())
    result = score.report()
    for current in (saved,result):
        del current["cpu"],current["cost"]
    assert json.loads(json.dumps(result))==saved
    with (panel.ROOT/"results.csv").open() as stream:
        assert list(csv.reader(stream))==[list(map(str,row)) for row in score.table(result)]
    for name,visits in score.PHASES.items():
        trials = saved["groups"][name]["trial"]
        assert all(v["n"]==len(visits)*len(panel.FAMILY) for v in trials.values())
        for a,b in score.COMPARISONS:
            pair = saved["groups"][name]["pairs"][f"{a}_{b}"]
            for key,metric in (("power","runs"),("strict","strict")):
                for mode,side in ((a,"gained"),(b,"displaced")):
                    count = np.add(pair[key]["retained"],pair[key][side])
                    np.testing.assert_array_equal(count,trials[mode][metric])


def test_geometry_common_support_and_exposure():
    contact = [0.,0.,40.,0.,0.,0.,0.,-80.,.3,0.]
    other = [0.,0.,20.,0.,0.,0.,0.,120.,.3,0.]
    a = dict(active=True,power=0,end=.7,hits=[contact]*3)
    b = dict(active=True,power=2,end=.7,hits=[other]*3)
    trials = [dict(a=a,b=b),dict(a=b,b=dict(a,end=.2)),dict(a=a,b=dict(b,active=False))]
    x,y,z = score.geometry(trials,"a","b")
    assert x["n"]==y["n"]==1 and not z["n"]
    assert x["median_radius_mm"]==[40.,20.] and x["farther"]==1
    assert x["median_side_mm_s"]==[80.,120.] and x["slower"]==1
