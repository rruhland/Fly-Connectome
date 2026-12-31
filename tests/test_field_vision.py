"""Public marks, synthetic timings, no simulator or live imports."""
from dataclasses import FrozenInstanceError, replace
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.continual import field_receipts as fr
from scripts.continual import field_vision as fv
from scripts.continual import field_vision_score as score


def scene(name="clear", h=.22, dt=.032, phase=.25):
    return list(score.challenge(name, h, dt, phase))


def evaluate(rows, lag=.04):
    observer = fv.Observer(image_age=lag)
    return [observer.observe_frames(*row) for row in rows]


def test_portable_module():
    result = subprocess.run([sys.executable, "-I", "-S", "-B", fv.__file__], check=True,
                            capture_output=True)
    assert not result.stdout and not result.stderr


def test_public_observation_only():
    a, b = fv.Observer(), fv.Observer()
    for event in fr.iter_events(fr.load(score.EXAMPLES/"001.json")):
        if isinstance(event, fr.Observation):
            # A sparse object fails on any attempt to read a policy or
            # activation field. The independent camera points are also erased.
            frames = tuple(replace(f, point=None) for f in event.frames)
            minimal = SimpleNamespace(time=event.time, frames=frames, blade=event.blade)
            assert a.observe(event) == b.observe(minimal)


def test_prefix_equivalence_and_single_read_cues():
    rows = scene()
    before = evaluate(rows)
    changed = [(now, blade, frames if now <= .170 else ()) for now, blade, frames in rows]
    after = evaluate(changed)
    assert [e for e in before if e.time <= .17] == [e for e in after if e.time <= .17]
    assert sum(e.engage for e in before) == 1
    assert not any(e.rebound for e in after)
    assert any(e.rebound for e in before)
    assert all(not e.rebound or e.confirmed for e in before)
    assert before[-1].confirmed and after[-1].confirmed
    assert after[-1].offset is None and after[-1].reason == "stale"
    with pytest.raises(FrozenInstanceError):
        before[-1].age = -1


def test_offset_velocity_and_projection_use_exposure():
    for e in evaluate(scene()):
        if e.engage:
            assert e.stamp <= e.time and e.age == pytest.approx(e.time-e.stamp+.04)
            t = e.stamp-.04
            assert e.offset[1] == pytest.approx(.22-.5*fv.G*t*t, abs=.001)
            assert e.velocity[1] == pytest.approx(-fv.G*t, abs=.018)
            assert e.projected[1] == pytest.approx(.22-.5*fv.G*e.time**2, abs=.003)
            assert e.sigma > 0
            break
    else:
        pytest.fail("Expected a visible descent")


def test_lateral_direction_and_relative_height():
    f = fr.Frame(.04, .05, (325., 355.), (345., 285., 21.), None, None, None, False, None)
    e = fv.Observer().observe_frames(.06, score.BLADE, (f,))
    assert e.offset == pytest.approx((.019, .0665))
    assert e.projected is None and e.velocity is None and not e.engage


def test_lag_readout_and_crossing_abstention():
    estimates = evaluate(scene())
    assert all(e.projected is None for e in estimates if e.crossing)
    assert any(e.crossing and e.offset is not None for e in estimates)
    old = evaluate(scene(), lag=.125)
    assert all(e.projected is None and not e.engage for e in old)
    assert all(e.sigma is None or e.sigma > 0 for e in estimates)


def test_same_host_stamp_and_later_processing_rejected():
    now, blade, frames = next(r for r in scene() if r[2])
    f = frames[-1]
    for bad in (replace(f, processed=now+.001), replace(f, stamp=now+.01),
                replace(f, wrist_processed=now+.04), replace(f, wrist_stamp=f.stamp-.066),
                replace(f, ball=(3., 3., -1.)), replace(f, face=(float("inf"), 5.))):
        with pytest.raises(ValueError):
            fv.Observer().observe_frames(now, blade, (bad,))
    o = fv.Observer()
    o.observe_frames(now, blade, (f,))
    with pytest.raises(ValueError):
        o.observe_frames(now+.033, blade, (f,))


def test_nonmonotonic_reads_and_missing_setup():
    o = fv.Observer()
    assert o.observe_frames(0., None, ()).offset is None
    with pytest.raises(ValueError):
        o.observe_frames(0., None, ())
    with pytest.raises(ValueError):
        fv.Observer(image_age=-1.)
    with pytest.raises(ValueError):
        fv.Observer().observe_frames(.1, (0., 0., 4.), ())


def test_repeated_wrist_exposure_cannot_grant_release():
    rows = [(t, blade, tuple(replace(f, wrist_repeated=True) if t > .02 else f for f in frames))
            for t, blade, frames in scene()]
    results = evaluate(rows)
    assert any(e.candidate for e in results)
    assert not any(e.confirmed or e.engage for e in results)


@pytest.mark.parametrize("name", [c for c in score.NEGATIVE if c != "copied_fall"])
def test_strict_negative(name):
    for phase in (0., .25, .50, .75):
        rows = evaluate(scene(name, phase=phase))
        assert not any(e.confirmed or e.engage or e.rebound for e in rows)


def test_indistinguishable_hand_is_a_known_failure():
    a = scene("clear")
    b = scene("copied_fall")
    prefix = [x for x in a if x[0] <= .167]
    assert prefix == [x for x in b if x[0] <= .167]
    assert evaluate(a)[:len(prefix)] == evaluate(b)[:len(prefix)]
    assert any(e.engage for e in evaluate(b))
    assert not any(e.rebound for e in evaluate(b))


def test_enlargement_requires_track_and_matching_approach():
    track = fv._Track()
    assert not track.push(fv._Mark(0., 0., .2, 1.52))[0]
    assert track.push(fv._Mark(.032, 0., .20, 1.))[0]
    assert track.push(fv._Mark(.064, 0., .17, 1.2))[0]
    assert not track.push(fv._Mark(.096, .045, .125, 1.5))[0]
    assert track.push(fv._Mark(.096, 0., .125, 1.5))[0]
    assert track.push(fv._Mark(.128, 0., .075, 1.55))[0]
    assert not track.push(fv._Mark(.160, 0., .050, 1.80))[0]


def test_falling_face_does_not_count_as_ball_rise():
    track = fv._Track()
    sequence = [(0., .113, .113), (.032, .070, .070), (.064, .036, .036), (.096, .058, .036)]
    for t, gap, up in sequence:
        ok, _, turn = track.push(fv._Mark(t, 0., gap, 1., 0., up))
        assert ok and not turn


def test_missing_first_low_does_not_gain_following_grade():
    stamps = [(.00, .120), (.04, None), (.08, .05), (.12, .071),
              (.16, .095), (.20, .060), (.24, .043), (.28, .051)]
    assert score.lows(stamps) == [None, .24]
    assert score.lead(None, .10, .040) is None


def test_legacy_examples_and_no_contact_assumptions():
    examples, panels = score.development({})
    assert len(examples) == 3 and all(r["turns"] for r in examples)
    assert [r["engage_ms"] for r in examples] == [0., 33.33, 0.]
    carried = [p for p in panels if p["offer"] == 8]
    assert len(carried) == score.count(carried, "candidate_ms") == 8
    assert score.count(carried, "pilot_ms") == 4 and score.count(carried, "engage_ms") == 0
    assert score.count(panels, "engage_ms") == 11


def test_public_timing_counts_never_grant_engagement():
    rows = json.loads((score.ROOT/"desk65.json").read_bytes())
    assert len(rows) == 8 and not score.count(rows, "engage_ms")
    assert sum(r["frames"] for r in rows) == 225
    assert sum(r["active_reads"] for r in rows) == 205
    assert score.budget(rows, "candidate_lead_ms")["ahead"]["67"] == 5
    assert score.budget(rows, "rise_to_second_ms")["ahead"]["67"] == 7
