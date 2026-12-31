"""CL1998. Observable geometry, timing and held scoring invariants."""
from dataclasses import replace
from hashlib import sha256
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.continual import descent_reference as d, descent_reference_pixels as pixels
from scripts.continual import descent_reference_score as score
from scripts.continual.descent_reference_panel import ROOT,load


@pytest.fixture(scope="module",autouse=True)
def single_thread():
    prior = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(prior)


def test_public_code_has_no_plant():
    for module in (d,pixels):
        imported = set()
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node,ast.Import):
                imported.update(v.name for v in node.names)
            if isinstance(node,ast.ImportFrom):
                imported.add(node.module)
        assert imported <= {"dataclasses","math","cv2","numpy","support_arc","ready_orientation"}


@pytest.mark.parametrize("alpha",np.deg2rad([-7.,0.,6.]))
@pytest.mark.parametrize("speed",[-.08,0.,.08])
@pytest.mark.parametrize("depth",[-.16,.16])
def test_exact_rebound_geometry_and_velocity(alpha,speed,depth):
    # Orthogonal horizontal/dip basis, true slope invisible from a single mark.
    dt = np.arange(-3,4)*.036
    dip = .08
    c = np.sqrt(1.-dip**2)
    vertical = .5*d.G*dt**2
    lateral = .05+speed*dt
    z = .5-depth*dt*c+vertical*dip
    v = .03+vertical*c+depth*dt*dip
    x = np.cos(alpha)*lateral+np.sin(alpha)*v
    y = -np.sin(alpha)*lateral+np.cos(alpha)*v
    normal = (-np.sin(alpha)*c,-np.cos(alpha)*c,-dip)
    radius = d.RADIUS*d.F/z+.55
    marks = np.stack([dt,319.5+d.F*x/z,239.5+d.F*y/z,radius,np.ones(len(dt))],axis=1)
    arc = d.measure((320,155,22),marks,normal,"area",False)
    assert arc.axis.roll==pytest.approx(alpha,abs=1.e-8)
    assert arc.lateral(arc.axis)==pytest.approx(speed,abs=1.e-8)
    assert arc.depth==pytest.approx(depth,abs=1.e-8)
    assert d.tilt(normal,arc.axis).tilt==pytest.approx(0.,abs=1.e-8)


def test_depth_separation_requires_area_evidence():
    x = np.ones((6,5))
    x[:,4] = 0.
    _,_,v = d.depth_scale(np.arange(6)*.033,x,22.,.08,True)
    assert v is None


def test_color_mass_survives_motion():
    blank = np.full((240,320,3),160,np.uint8)
    color = np.array([14,113,221],dtype=np.float32)
    mixed = []
    for step in range(-5,6):
        frame = blank.copy()
        cv2.circle(frame,(160,120+step*5),20,tuple(map(int,color)),-1)
        mixed.append(frame)
    result = pixels.silhouette(blank,np.uint8(np.mean(mixed,0)),(160.,120.),20.,color)
    assert result is not None
    x,y,r = result
    assert abs(x-160.)<.1 and abs(y-120.)<.1
    assert abs(20.-r)<1.
    assert pixels.silhouette(blank,blank,(160.,120.),20.,color) is None


def test_empty_and_future_evidence():
    assert d.tilt(None,d.Axis(.2,.04))==d.MISSING
    assert d.combine([None]) is None
    assert d.lesson(None,None,True) is None
    assert d.observed([],None,None)==(None,None,False,None)
    sample = pixels.Sample(.1,.07,None,None)
    with pytest.raises(ValueError):
        d.points([sample],(320.,350.))
    frame = SimpleNamespace(stamp=.04,processed=.08,ball=None)
    with pytest.raises(ValueError):
        pixels.Clip().read(.06,None,(frame,),None)
    with pytest.raises(ValueError):
        pixels.Clip().read(.10,None,(frame,frame),None)


def test_memory_prefix_and_motion():
    r = load("pilot")["rows"][0]
    rows = list(score.rows(r))
    cut = r["cue"]
    active = score.clip(r,[p for p in rows if p.read<=cut])
    m = d.Memory()
    assert m.begin(active)==d.MISSING
    early = m.read(live=True)
    assert early.present
    assert m.finish() is None
    assert not m.axes
    with pytest.raises(ValueError):
        m.finish()
    with pytest.raises(ValueError):
        m.begin(active)
    complete = score.clip(r,rows)
    assert m.begin(complete)==d.MISSING
    assert m.finish()
    later = score.clip(r,[])
    assert m.begin(later).present
    assert m.finish() is None
    newer = score.clip(r,[])
    newer.mark.center = (newer.mark.center[0]+32.,newer.mark.center[1])
    assert m.begin(newer)==d.MISSING
    assert not m.axes


def test_zero_fallback_on_all_offers():
    result = score.score([(np.deg2rad(4.),d.MISSING),(0.,d.Reading(.1,.02,True))])
    assert result["n"]==2 and result["seen"]==1 and result["false_two"]==1
    assert result["mae"]==pytest.approx((4.+np.rad2deg(.1))/2.)


def test_locks():
    for pin in ("bank","estimator"):
        for line in (ROOT/(pin+".sha256")).read_text().splitlines():
            digest,source = line.split("  ",1)
            if Path(source)==ROOT/"pilot.json.gz":
                continue # Recorded runtime changes in a new optical acquisition.
            assert sha256(Path(source).read_bytes()).hexdigest()==digest


def test_score_from_saved_observations():
    reference = json.loads((ROOT/"summary.json").read_text())
    fresh = score.report()
    for k in ("cost","cpu"):
        del reference[k],fresh[k]
    assert reference==json.loads(json.dumps(fresh,default=lambda x:x.tolist()))
    for name,row in reference["main"].items():
        assert row["all"]["area"]["n"]==score.N*8
        assert row["prior"]["prior"]["n"]==score.N*7
        assert row["history"]["8"]["offers"]["pooled"]["n"]==score.N
