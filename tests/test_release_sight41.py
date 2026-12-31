"""Causality, rotation and matched support tests on CL2041."""
import ast
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import release_sight41_report as study
from scripts.continual.release_sight41_report import scene,fit,learner,archive,ROOT

optics = scene.public


def test_observer_and_readout_have_no_court_or_command_imports():
    for mod in (optics,learner):
        tree = ast.parse(Path(mod.__file__).read_text())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                imports.update([node.module] if getattr(node,"module",None) else
                               [x.name for x in node.names])
        assert imports<={"dataclasses","math","numpy","cv2","release_optics","support_arc",
                         "release_sight41"}


def test_angle_origin_and_reflection_leave_descriptor_unchanged():
    rng = np.random.default_rng(204190)
    a,b = (optics.Shape(rng.random((3,optics.SECTORS)),1.,.05) for _ in range(2))
    ref = optics.describe(a,b)
    for turn in range(optics.SECTORS):
        for sign in (-1,1):
            def moved(q):
                return replace(q,sectors=np.roll(q.sectors[:,::sign],turn,axis=1))
            np.testing.assert_allclose(optics.describe(moved(a),moved(b)),ref,atol=1.e-12)


def test_shifted_opposed_fingers_include_both_contact_and_noncontact():
    center = np.array([0.,0.,.22])
    for k,held in (("near",False),("contact",True)):
        hand = scene.Rounded(center,20414000,k,True)
        frame = SimpleNamespace(ball=center-[0.,0.,.04])
        ball,capsules = hand.scene(.09,frame)
        distance = [np.linalg.norm(x-ball)-r-.020 for x,_,r in capsules[-2:]]
        assert max(distance)>=.0099
        if held:
            assert abs(min(distance))<1.e-12
        else:
            assert min(distance)>.0099


def test_reissue_public_images_and_reject_unavailable():
    import cv2
    cv2.setNumThreads(1)
    spec = archive.load(fit.FILE)["models"]["both"]["spec"]
    stored = archive.load(ROOT/"original-0.json.gz")["trials"]["drop"]
    view = scene.view("original",0,"drop")
    _,_,params,law = scene.setup.body(0)
    world = scene.setup.delivery.sim.Court(params[0],law)
    data = world.start
    observer = learner.Public(spec)
    no_images = learner.Public(spec)
    fresh = learner.Evidence(learner.Readout(spec))
    mismatch = optics.Observer()
    rejected = False
    for r in stored["rows"]:
        batch = view.step(data)
        now = float(data[-1,0])
        assert scene.review._digest(view.images)==r["hashes"]
        obs = observer.read(now,view.blade,batch,view.images)
        assert obs==fresh.update(r["evidence"])
        unknown = no_images.read(now,view.blade,batch,None)
        assert unknown["score"] is None and not unknown["learned"]
        if not rejected:
            if observer.camera.initial is not None and view.images.side:
                late = replace(view.images.side[-1],processed=now+1.)
                edited = replace(view.images,side=(*view.images.side[:-1],late))
                with pytest.raises(ValueError):
                    mismatch.read(now,view.blade,batch,edited)
                rejected = True
            else:
                mismatch.read(now,view.blade,batch,view.images)
        data = world.step(np.zeros((1,5)),dense=True)[0]
    assert rejected


def test_hidden_prefix_and_matched_timing_are_not_ground_truth_features():
    assert fit.inputs()==fit.LOCK.read_text()
    reference = fit.cases("original")
    history = study.calibration()
    assert not study.fits(5./30.,1./30.,.2)
    assert sum(t["observed"] for group in history for t in group)==22
    assert len(history)==12
    assert [len(t) for t in history]==[5]*12
    assert all(t[0]["delay"] in (1./30.,2./30.) for t in history)
    for i,g in enumerate(reference):
        a,b = (g["trials"][k] for k in ("drop","line"))
        assert scene.common(a,b)==g["different"]>=4
        assert a["first"] is not None and b["first"] is None
        results = study.review(g,study.models(),history[i][0]["delay"])
        assert results["different"]==g["different"]


def test_every_visible_and_unresolved_offer_remains_in_the_denominator():
    summary = json.loads((ROOT/"summary.json").read_text())["panels"]
    for key,sizes in (("original",(24,60,12)),("shift",(36,72,12))):
        assert len(fit.cases(key))==12
        for stats in summary[key]["methods"].values():
            for label,n in zip(("positive","visible","hidden"),sizes,strict=True):
                assert stats[label]["n"]==stats[label]["observed"]+stats[label]["miss"]==n
        line = summary[key]["methods"]["learned"]["hidden"]
        assert line["identical"]<=line["observed"]
    old = summary["original"]["methods"]
    assert old["paired"]["visible"]["observed"]+old["paired"]["hidden"]["observed"]==59
    assert old["cross"]["oblique"]["timely"]==0


def test_color_intervention_keeps_geometry_and_timing():
    result = json.loads((ROOT/"color.json").read_text())
    changed = fit.cases("shift")
    for name in ("darker","neutral"):
        for i in result["rooms"]:
            row = archive.load(ROOT/f"color-{name}-{i}.json.gz")
            assert row["color"]==result["palette"][name]
            for label,t in row["trials"].items():
                reference = changed[i]["trials"][label]
                assert t["first"]==reference["first"]
                assert [r["time"] for r in t["rows"]]==[r["time"] for r in reference["rows"]]
                assert t["rows"][0]["hashes"]!=reference["rows"][0]["hashes"]
