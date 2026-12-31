"""CL1994. Public conic geometry, time checks and complete comparisons."""
import ast
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.continual import ready_orientation as read, ready_orientation_challenge as run
from scripts.continual import ready_orientation_scene as scene, ready_orientation_gravity as gravity
from scripts.continual import ready_orientation_rim as rim, ready_orientation_pairs as shift
from scripts.continual import ready_orientation_practice as practice, ready_orientation_train as practice_noise
from scripts.continual import ready_orientation_report as scores
from scripts.continual.release_optics import Image


@pytest.fixture(scope="module",autouse=True)
def one_thread():
    prior = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(prior)


def test_public_modules_no_plant_or_labels():
    for module in (read,gravity,rim,shift):
        imports = set()
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node,ast.Import):
                imports.update(n.name for n in node.names)
            elif isinstance(node,ast.ImportFrom):
                imports.update([node.module] if node.module else [n.name for n in node.names])
        assert imports <= {"numpy","dataclasses","cv2","math","desk_marks",
                           "ready_orientation","ready_orientation_gravity"}


def fit(points):
    center,(a,b),angle = cv2.fitEllipse(np.float32(points))
    u = np.deg2rad(angle)
    rotation = np.array([[np.cos(u),-np.sin(u)],[np.sin(u),np.cos(u)]])
    return np.array(center),rotation@np.diag([a*a/4,b*b/4])@rotation.T


@pytest.mark.parametrize("theta",(-4.,0.,4.))
@pytest.mark.parametrize("wrist",(False,True))
def test_exact_projected_normal_and_underside(theta,wrist):
    body = scene.Setup(scene.camera.Rig(),.076,-.08,scene.camera.Sensor(),.092,12420,322)
    lenses,tool = scene.geometry(body,np.deg2rad(theta))
    lens = lenses[int(wrist)]
    coords = tool.base+scene.camera.PADDLE*scene.camera.CIRCLE@tool.rotation[:,:2].T
    normal = tool.rotation[:,2]
    c,B = fit(lens.project(coords+.006*normal))
    reading = read.ellipse(c,B,lens.width,lens.height,lens.focal)
    np.testing.assert_allclose(reading.normal,lens.axes@normal,atol=2.e-5)
    up = gravity.Gravity(tuple(lens.axes[:,2]),5,1.,.75,0.)
    value = gravity.measured(reading,up,wrist)
    assert value.present and np.rad2deg(value.tilt)==pytest.approx(theta,abs=.001)
    if wrist:
        expected_c,expected_B = fit(lens.project(coords-.006*normal))
        lower_c,lower_B = rim.lower(c,B,lens.focal)
        np.testing.assert_allclose(lower_c,expected_c,atol=.001)
        np.testing.assert_allclose(lower_B,expected_B,atol=.03)


@pytest.mark.parametrize("bad",(None, np.diag([-4.,90.]), np.eye(2)*70**2,
                                np.eye(2)*np.nan, np.ones((3,2))))
def test_no_orientation_from_invalid_ellipse(bad):
    assert read.ellipse([300.,210.],bad) is None


def test_raw_adapter_requires_available_side():
    model = scene.draw(55555,300)
    a,b = scene.render(model,.011,"panels")
    mark = read.detect(a)
    assert mark is not None
    blade = (*mark.center,mark.radius)
    ready = Image(-.50,-.49,a)
    frames = (SimpleNamespace(stamp=-.40),)
    inputs = SimpleNamespace(empty_side=ready,empty_wrist=Image(-.50,-.498,b))
    sample = read.estimate(frames,blade,inputs)
    assert sample.present and sample==read.from_empty(ready,blade,-.41)
    assert not read.estimate((),blade,inputs).present
    assert not read.estimate(frames,None,inputs).present
    assert not read.estimate(frames,blade,None).present
    assert not read.from_empty(ready,blade,-.497).present
    assert not read.from_empty(replace(ready,bgr=b),blade,.1).present
    assert not read.from_empty(ready,(*blade[:2],1.6*blade[2]),0.).present
    assert not rim.estimate(inputs,-.55).present
    other = gravity.inspect(b)
    combined = gravity.pair(gravity.inspect(a)[2],rim.calibrated(b,other[1])[0])
    assert rim.estimate(inputs,.01)==combined


def test_missing_vertical_and_disagreement():
    model = scene.draw(55555,301)
    a,b = scene.render(model,.011,"plain")
    assert not gravity.inspect(a)[-1].present
    assert not gravity.inspect(b)[-1].present
    bad = gravity.pair(read.Reading(-.09,.012,True),read.Reading(.07,.012,True))
    assert not bad.present
    assert not shift.resolve(bad,read.MISSING).present
    assert shift.wrist_change(None,None)==read.MISSING


def test_unlabeled_stationary_identical_views():
    result = run.indistinguishable(0)
    assert result["changes"] == [0,0]
    assert result["first"]==result["second"]
    recorded = practice.load("ambiguity")
    s = scores.ambiguity(recorded)
    assert s["same_observations"]==8 and s["same_spin_images"]==12
    assert s["drift"]["-25.0"]["motion_mm"][1]>0>s["drift"]["25.0"]["motion_mm"][1]


def test_practice_sampler_is_vectorized_and_reproducible():
    angles = np.zeros((3,18))
    a = practice_noise.draw(np.random.default_rng(129),angles)
    b = practice_noise.draw(np.random.default_rng(129),angles+.044)
    assert a[0].shape==a[1].shape==a[2].shape==angles.shape
    np.testing.assert_allclose(b[0][a[2]]-a[0][a[2]],.044,atol=1.e-12)
    np.testing.assert_allclose(a[1],b[1])
    np.testing.assert_array_equal(a[2],b[2])
    assert np.all(a[2])
    assert abs(a[0]).max()<.02


def test_motion_checks_use_final_supported_read():
    poses = list(run.poses())
    assert len(poses)==44 and len([r for r in poses if r[2]==0.])==11
    for _,arm,angle,_ in poses:
        assert abs(arm.rotation[1][2]-np.sin(angle))<.012


def test_wrong_or_missing_counts():
    result = scores.metric([(4.,dict(seen=False,angle=4.,sigma=2.)),
                            (0.,dict(seen=True,angle=5.,sigma=.1)),
                            (-4.,dict(seen=True,angle=-4.,sigma=2.))])
    assert result["mae"]==3 and result["missing"]==1 and result["above_two"]==2
    assert result["wrong_sign"]==0 and result["false_two"]==1
    assert result["newly_correct"]==result["displaced"]==1


def test_frozen_sources():
    for label in ("sensor","lock","delivery"):
        for line in (practice.ROOT/f"{label}.sha256").read_text().splitlines():
            value,path = line.split("  ",1)
            # Practice and pilot archives include measured runtime. Fresh
            # reproductions recompute the numeric outputs below.
            if Path(path) in {practice.ROOT/"practice.json.gz",practice.ROOT/"pilot.json.gz"}:
                continue
            assert sha256(Path(path).read_bytes()).hexdigest()==value


def test_all_held_metrics():
    original = json.loads((practice.ROOT/"summary.json").read_text())
    fresh = scores.report()
    for k in ("cpu","cost"):
        del original[k],fresh[k]
    assert original==json.loads(json.dumps(fresh))
    assert original["delivery"]["all"]["one"]["n"]==72
    assert all(v["side"]["n"]==run.N*3 for v in original["static"].values())
    for group in original["moving"].values():
        assert all(v["n"]==44 for v in group["all"]["change"].values())
