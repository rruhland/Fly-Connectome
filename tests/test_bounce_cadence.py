"""Paired blurred boundaries and offline clock isolation."""
import cv2
import numpy as np
import pytest

from scripts.bouncing.cadence_audit import verify
from scripts.bouncing.cadence_score import Comparison, TIMING
from scripts.bouncing.exposure_score import expose
from scripts.continual.bounce_cadence import Boundary, sweep
from scripts.continual.bounce_scene import IDENTITY


def test_distinct_dated_views_require_broadening_on_both_sides():
    assert sweep((.18,.19),(.32,.24),.02,.048)
    assert not sweep((.18,.19),(.32,.24),.06,.048)
    assert not sweep((.18,.19),(.32,.24),.02,.12)
    assert not sweep((.18,.19),(.32,.01),.02,.048)
    assert not sweep((.18,.19),None,.02,.048)
    assert not sweep((.18,.19),(.56,.24),-.02,.048)
    assert not sweep((.18,.19),(.32,.24),np.nan,.048)


def sequence(rule,*,reused=False,missing=False):
    timing = []
    blade = [320.,380.,80.]
    detector = Boundary(blade,timing,rule)
    for i in range(10):
        t = i*.048
        moving = i==9
        offsets = np.linspace(0.,10.,15) if moving else np.zeros(1)
        image = np.full((480,640,3),76,np.uint8)
        points = np.column_stack([np.full(len(offsets),320.),140.+offsets])
        expose(image,points,20,np.array([25.,138.,240.]))
        image = cv2.GaussianBlur(image,(5,5),1.)
        detector.frame = t,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),IDENTITY
        detector.color = image
        detector.wrist_color = None if missing and moving else image
        timing.append(timing[-1] if reused and moving else [t,t+.001])
        mark = [320.,140.+offsets.mean(),20.]
        detector.observe(t,mark,mark,blade[:2])
        if not moving:
            assert not detector.released
    return detector


def test_early_pair_needs_independent_exposures_and_visible_support_when_guarded():
    assert sequence("paired").cue=="boundary"
    assert not sequence("paired",reused=True).released
    assert not sequence("paired",missing=True).released
    assert not sequence("separate").released
    assert not sequence("guarded").released


def test_camera_treatment_copies_prior_only_in_matched_panels():
    for mode in ("timing","controls20"):
        panel = Comparison({},False,mode)
        memory,weights = dict.fromkeys(panel.roles,None),dict.fromkeys(panel.roles,0.)
        memory["prior"] = object()
        weights["prior"] = .7
        panel.previous["prior"] = object()
        panel.history(memory,weights)
        if mode=="timing":
            assert all(memory[k] is memory["prior"] and weights[k]==.7 and
                       panel.previous[k] is panel.previous["prior"] for k in panel.roles)
        else:
            assert memory["relative"] is None and weights["relative"]==0.
            assert "relative" not in panel.previous


def test_timing_audit_rejects_scene_delay_and_activation_mismatches():
    row = {k:dict(scene=[.2],initial_tick=2,acquired=True,weight=.2,carried=True,lead=3.,
                  shutter=12 if optics==20 else 8,delay_ms=39 if optics==20 else 24,
                  lag_ms=70-saving,at=130 if hz==20 else 94,cue="edge",timing=(hz,optics,saving))
           for k,(hz,optics,saving) in TIMING.items()}
    verify(row,"timing")
    row["prompt30"]["at"] -= 1
    with pytest.raises(ValueError,match="observations"):
        verify(row,"timing")
    row["prompt30"]["at"] += 1
    row["short"]["delay_ms"] += 1
    with pytest.raises(ValueError,match="clock"):
        verify(row,"timing")
    row["short"]["scene"] = [.22]
    with pytest.raises(ValueError,match="conditions"):
        verify(row,"timing")
