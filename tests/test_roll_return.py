"""CL2001. Public retrieval, causal onset latching and reissue of every command."""
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.continual import roll_return as motor, roll_return_panel as panel
from scripts.continual import roll_return_score as grade
from scripts.continual import descent_reference_panel as optical
from scripts.continual import descent_reference_pixels as observation
from scripts.continual.field_session import Cue


@pytest.fixture(scope="module",autouse=True)
def single_thread():
    old = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(old)


def session(mode):
    actor = panel.agent()
    with np.load(panel.GAINS) as source:
        return motor.Session(actor.weights(),source["gains"],actor.estimate().values(),
                             motor.Visits(),mode)


def test_public_dependencies():
    imported = set()
    for node in ast.walk(ast.parse(Path(motor.__file__).read_text())):
        if isinstance(node,ast.Import):
            imported.update(n.name for n in node.names)
        if isinstance(node,ast.ImportFrom):
            imported.update([node.module] if node.module else [n.name for n in node.names])
    assert imported=={"cv2","numpy","math","dataclasses","descent_reference",
                      "descent_reference_pixels","ready_orientation","edge_return_session",
                      "support_arc_feedback"}


def test_descriptor_ignores_blade_and_rejects_blank():
    rng = np.random.default_rng(14)
    scene = rng.integers(40,235,(60,80,3),dtype=np.uint8)
    image = cv2.resize(scene,(640,480))
    later = image.copy()
    later[224:] = 0
    other = np.flip(image,axis=1).copy()
    bank = motor.Visits()
    def match(view):
        return bank.find(SimpleNamespace(reference=view))
    memory,i = match(image)
    assert i==0 and match(later)==(memory,0)
    assert match(other)[1]==1
    assert match(image)==(memory,0)
    assert match(None)[1] is None
    assert match(np.zeros_like(image))[1] is None


def test_first_latch_uses_only_delivered_prefix():
    trial = optical.load("pilot")["rows"][0]
    t = trial["cue"]
    instance = session("live")
    instance.when = t
    instance.clip.mark = SimpleNamespace(normal=trial["normal"],center=trial["center"])
    samples = [observation.Sample(**v) for v in trial["frames"]]
    instance.clip.rows = [p for p in samples if p.read<=t]
    assert not instance.initial(SimpleNamespace()).present
    prefix = instance.gravity.read(live=True)
    assert prefix.present
    instance.latch()
    value = instance.orientation
    assert value.present and abs(value.tilt)<abs(prefix.tilt)
    assert instance.decision==t
    assert instance.signal=="provisional"
    assert not instance.gravity.axes
    instance.clip.rows = samples
    instance.infer(np.zeros(3),np.zeros(3),np.zeros(3),np.zeros(3),
                   Cue(t,.22,-.5,.03,.005,.001))
    assert instance.orientation==value and instance.decision==t
    instance.finish()
    assert instance.gravity.axes


@pytest.mark.parametrize("angle",[-.12,0.,.11])
def test_de_rotate_lateral_only(monkeypatch,angle):
    seen = {}
    def infer(self,ref,rate,q,dq,cue):
        seen.update(speed=self.screen.speed,x=cue.lateral,y=cue.height,vy=cue.speed)
        return np.zeros(3)
    monkeypatch.setattr(motor.motor.Session,"infer",infer)
    instance = session("rotated")
    instance.roll = motor.gravity.Axis(angle,.003)
    instance.decision = .12
    c,s = np.cos(angle),np.sin(angle)
    x,h,v,d = .008,.100,.04,1.8
    instance.screen.speed = c*v+s*d
    instance.screen.down = c*d-s*v
    slot = Cue(.16,c*h+s*x,-instance.screen.down,.04,c*x-s*h,.2)
    u = np.zeros(3)
    instance.infer(u,u,u,u,slot)
    assert seen["speed"]==pytest.approx(v) and seen["x"]==pytest.approx(x)
    assert seen["y"]==slot.height and seen["vy"]==slot.speed
    assert instance.screen.speed==c*v+s*d


def test_screen_on_accepted_frame_only():
    reader = motor.Screen()
    blade = (350.,360.,76.)
    def feed(t,y,accepted=None):
        sample = SimpleNamespace(stamp=t,processed=t+.002,ball=(350.+t*80,y,22.),face=blade[:2])
        return reader.read((sample,),blade,t if accepted is None else accepted,t+.02)
    assert feed(.04,150.)[1] is False
    assert feed(.08,174.)[1] is True
    assert reader.speed==pytest.approx(.08)
    assert reader.down==pytest.approx(.60)
    assert feed(.12,200.,.11)[1] is False
    assert reader.down==pytest.approx(.60)


def test_schedules_and_protocol():
    seeds = set()
    for i in range(8):
        rows = list(panel.schedule(panel.SEED,i))
        assert [stage for _,_,_,stage in rows]==[0,0,1,1,0,0]
        assert rows[0][2]==rows[4][2]
        assert rows[0][2][2].angle*rows[2][2][2].angle<0.
        assert rows[0][0][108]!=rows[4][0][108]
        for _,seed,_,_ in rows:
            assert seed not in seeds and not 91000000<=seed<=91099999
            seeds.add(seed)
    assert len(seeds)==48


def test_pilot_reissues_and_one_responsive_reproduction():
    rows = panel.load("pilot")["rows"]
    grade.verify(rows,panel.PILOT,(1,),("live","rotated"))
    p,seed,config,_ = next(panel.schedule(panel.PILOT,1))
    with np.load(panel.GAINS) as data:
        actual = panel.trial(panel.agent(),motor.Visits(),data["gains"],"rotated",p,seed,config)
    expected = rows[0]["arms"]["rotated"]
    for row in (actual,expected):
        del row["decision_ms"]
    assert json.loads(json.dumps(actual,default=lambda v:v.tolist()))==expected


def test_memory_uses_only_the_selected_slot_and_earlier_lessons():
    rows = [r["arms"]["rotated"] for r in panel.load("pilot")["rows"]]
    history = {}
    for r in rows[:4]:
        grade.verify_memory(history,r)
    assert rows[4]["signal"]=="prior" and rows[4]["learned"]==2
    with pytest.raises(AssertionError):
        grade.verify_memory(history,dict(rows[4],roll=rows[3]["roll"]))
    with pytest.raises(AssertionError):
        grade.verify_memory(history,dict(rows[4],roll=rows[4]["update"]))
    grade.verify_memory(history,rows[4])
    assert len(history[0])==3 and len(history[1])==2


def test_run_deltas_keep_displaced_wins():
    def row(n):
        return dict(power=n,strict=max(n-1,0),total=n+1,issued=[0.]*4,measured=[0.]*4)
    data = [dict(i=i,arms=dict(a=row(a),b=row(b)))
            for i,(a,b) in enumerate(((3,0),(0,2),(1,1)))]
    result = grade.contrast(data,"a","b")
    assert result["power"]["delta"]==1
    assert result["power"]["leave_one_out"]==[-2,3,1]
    assert result["power"]["gained"]==[1,1,1,0,0]
    assert result["power"]["displaced"]==[1,1,0,0,0]
    assert result["power"]["retained"]==[1,0,0,0,0]
    assert result["strict"]["gained"]==[1,1,0,0,0]
    assert result["strict"]["displaced"]==[1,0,0,0,0]


@pytest.mark.parametrize("speed,rise,time,expected",[
    (.05,.05,.7,"slow"),(.07,.044,.8,"short"),(.07,.05,1.1,"after_expiry"),
    (.07,.045,.98,"peak_truncated")])
def test_next_loss_separates_motion_from_expiry(speed,rise,time,expected):
    item = dict(active=True,power=0,end=30,hits=[[],[speed,rise,.01,time]])
    assert grade.cause(None,item)==expected
    assert grade.cause(None,dict(item,active=False))=="wait"


def test_frozen_inputs():
    for line in (panel.ROOT/"held.sha256").read_text().splitlines():
        value,path = line.split("  ",1)
        if Path(path)==panel.ROOT/"pilot.json.gz":
            continue # Measured CPU and per-read times change on reproduction.
        assert sha256(Path(path).read_bytes()).hexdigest()==value


def test_all_held_outcomes():
    original = json.loads((panel.ROOT/"summary.json").read_text())
    recent = grade.report()
    for row in (original,recent):
        del row["cost"],row["cpu"]
    assert json.loads(json.dumps(recent))==original
    with (panel.ROOT/"results.csv").open() as stream:
        assert list(csv.reader(stream))==[list(map(str,row)) for row in grade.table(recent)]
    for case,visits in grade.PHASES.items():
        group = original["groups"][case]
        assert {r["n"] for r in group["trial"].values()}=={8*len(visits)}
        for a,b in grade.OPTIONS:
            pair = group["pairs"][a+"_"+b]
            for key,stat in (("power","runs"),("strict","strict")):
                delta = pair[key]
                for side,flag in ((a,"gained"),(b,"displaced")):
                    np.testing.assert_array_equal(
                        np.add(delta["retained"],delta[flag]),group["trial"][side][stat])
    for mode,metrics in original["motion"]["all"]["trial"].items():
        assert metrics["active"]==original["groups"]["all"]["trial"][mode]["armed"]
        assert len(metrics["measured"])==len(metrics["issued"])==5
