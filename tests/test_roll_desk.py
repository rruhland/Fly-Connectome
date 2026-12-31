"""CL2009. Public read boundaries and separate regeneration of both kinds of evidence."""
import ast
from dataclasses import replace
from hashlib import sha256
from math import atan,cos,sin
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.continual import roll_desk as sensor, roll_desk_archive as archive
from scripts.continual import roll_desk_score as grade, roll_desk_panel as panel
from scripts.continual.descent_reference_pixels import Sample


@pytest.fixture(scope="module",autouse=True)
def single_thread():
    old = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(old)


def test_public_module_excludes_evaluation_and_archive():
    imported = set()
    for node in ast.walk(ast.parse(Path(sensor.__file__).read_text())):
        if isinstance(node,ast.Import):
            imported.update(n.name for n in node.names)
        if isinstance(node,ast.ImportFrom):
            imported.update([node.module] if node.module else [n.name for n in node.names])
    assert imported=={"dataclasses","math","cv2","numpy","descent_reference","ready_orientation"}


def test_frozen_inputs_and_extract():
    for line in (archive.ROOT/"held.sha256").read_text().splitlines():
        digest,name = line.split("  ",1)
        if Path(name)==archive.ROOT/"pilot.json.gz":
            continue
        assert sha256(Path(name).read_bytes()).hexdigest()==digest
    rows,digest = archive.read()
    assert digest=="a7e384daead46b4610fbd3bc2dbfeda9fc7d6a2a8bd225dc283c314d50ecdce8"
    assert len(rows)==225
    assert not {"face_x","face_y","ball_x","ball_y","ellipse","roll"} & rows[0].keys()


def test_no_flags_and_missing_absent():
    rows,_ = archive.read()
    assert archive.replay([dict(r,point="0",retained="0",approach="0",wrist="0") for r in rows])==archive.replay(rows)
    assert not list(archive.marks([dict(rows[0],dx_r="")],False))
    assert not list(archive.marks([dict(rows[0],face="0")],False))
    assert not list(archive.marks([dict(rows[0],ball_radius_ratio="1.45")],True))


def test_order_and_availability():
    with pytest.raises(ValueError):
        sensor.Mark(.03,.02,0.,1.)
    d = sensor.Descent()
    d.append(sensor.Mark(.01,.04,.2,7.))
    d.append(sensor.Mark(.03,.04,.1,6.))
    with pytest.raises(ValueError):
        d.append(sensor.Mark(.03,.05,.1,5.))
    assert not sensor.Apparent().update(d)


@pytest.mark.parametrize("slope",[-.10,0.,.08])
def test_known_quadratic_after_unknown_linear_speed(slope):
    def point(t):
        h = 11.-.5*9.81/.020*t*t
        return sensor.Mark(t,t+.01,.25-.30*t+h*slope,h)
    marks = [point(.03*k) for k in range(7)]
    f = sensor.forecast(marks[:3],slope)
    assert f.read==marks[2].read
    assert f.at(.18)==pytest.approx(marks[-1].dx)
    d = sensor.Descent()
    for p in marks:
        assert not d.append(p)
    assert d.append(sensor.Mark(.21,.22,.3,4.))
    memory = sensor.Apparent()
    assert memory.update(d)
    assert memory.slope==pytest.approx(slope)
    assert memory.slopes[0]==pytest.approx(slope)


def test_issued_curve_unchanged_by_later_marks_or_records():
    rows,_ = archive.read()
    before = archive.replay(rows)
    modified = [dict(r,dx_r="0") if int(r["id"])>=54 and float(r["read_ms"])>0 else r for r in rows]
    after = archive.replay(modified)
    assert before[:3]==after[:3]
    assert before[3]["issued"]==after[3]["issued"]
    assert before[3]["errors"]!=after[3]["errors"]
    assert before[4]["prior"]!=after[4]["prior"]
    for r in before:
        assert all(c["read"]<r["target"]["read"] for c in r["issued"].values())


@pytest.mark.parametrize("slope",[-.10,0.,.09])
def test_rebound_interior_uses_fixed_image_coordinates(slope):
    samples = []
    for k in range(-1,10):
        t = k*.032
        y = 310.-4905.*t*(.256-t) if 0<=k<=8 else 270.
        x = 330.+t*85.+slope*(y-310.)
        samples.append(Sample(t,t+.015,(x,y,20.),None))
    center = (325.,350.)
    value = sensor.observed_axis(samples,center)
    assert value and value.roll==pytest.approx(atan(slope))
    assert sensor.observed_axis(samples[:-1],center) is None
    assert sensor.observed_axis(samples,None) is None
    assert sensor.observed_axis([replace(p,raw=None) for p in samples],center) is None
    with pytest.raises(ValueError):
        sensor.observed_axis([replace(samples[0],read=-1.)],center)


def test_registration_blank_and_bad_input():
    empty = np.zeros((480,640,3),np.uint8)
    assert sensor.features(empty) is None
    assert sensor.features(empty[:10]) is None
    assert sensor.Reference(empty,sensor.gravity.Axis(.15,.01)).read(empty)==(sensor.face.MISSING,None)


def test_registration_sign_and_change_of_scale():
    rng = np.random.default_rng(121)
    points = rng.uniform([0.,0.],[580.,210.],(120,2))
    labels = rng.integers(0,255,(120,32),dtype=np.uint8)
    alpha = .14
    turn = np.array([[cos(alpha),sin(alpha)],[-sin(alpha),cos(alpha)]])
    a = sensor.Features(points,labels)
    b = sensor.Features(1.07*points@turn.T+12.,labels.copy())
    assert sensor.registration(a,b)==pytest.approx(alpha,abs=1.e-6)


def test_held_support_is_reported_even_on_missing_cases():
    data = grade.load("study")
    for cases in data["motion"].values():
        for mode in panel.STRESS:
            d = cases[mode]
            assert all(v["n"]==84 for v in d["scores"].values())
            assert len(d["lessons"])==96
            assert not any(r["ordinary"]["present"] or r["fallback"]["present"]
                           for r in d["lessons"] if r["j"]==0)
            if mode=="original":
                assert d["scores"]["ordinary"]["seen"]==84
            if mode=="short":
                assert d["scores"]["ordinary"]["seen"]==0
    assert sum(sum(x.values()) for x in data["negatives"].values())==0
    views = data["views"]["scores"]
    assert views["changed"]["registered"]["seen"]==0
    assert views["slant"]["registered"]["above_seen"]==12


@pytest.mark.parametrize("name",["pilot","study"])
def test_regeneration_preserves_all_non_timing_fields(name):
    grade.compare(name,grade.evaluate(name))
