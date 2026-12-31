"""CL1982. Public timing, sensor controls and complete responsive accounting."""
import ast
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.continual import field_vision_score as history
from scripts.continual import support_arc as arc, support_arc_challenge as trial
from scripts.continual import support_arc_buffer as buffer, support_arc_buffer_check as adapter
from scripts.continual import support_arc_radius as radius, support_arc_report as report
from scripts.continual.field_receipts import Frame


@pytest.fixture(scope="module", autouse=True)
def same_clock():
    n = cv2.getNumThreads()
    cv2.setNumThreads(1)
    yield
    cv2.setNumThreads(n)


def test_diagnostic_imports():
    from scripts.continual import support_arc_feedback as public, support_arc_retreat as later
    for module in (arc, buffer, public, later):
        imports = set()
        for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                imports.update([node.module] if node.module else [alias.name for alias in node.names])
        assert imports <= {"numpy", "dataclasses", "cv2", "release_optics",
                           "field_receipts", "math", "support_arc", "support_arc_feedback"}


def test_free_blurred_or_supported_same_ball():
    bg = np.full((200, 200, 3), (121, 139, 158), np.uint8)
    color = (19, 123, 248)
    mark = (100., 100., 20.)
    streak = []
    for y in range(84, 117, 2):
        im = bg.copy()
        cv2.circle(im, (100, y), 20, color, -1)
        streak.append(im)
    scene = np.mean(streak, axis=0).astype(np.uint8)
    ordinary = streak[8]
    sphere = arc.sample_color(ordinary, mark)
    assert np.array_equal(sphere, color)
    def read(image):
        return arc.measure(bg, image, mark, 20., sphere, True)
    assert abs(read(ordinary).span)<1e-6
    assert read(scene).span>.08
    assert read(scene).below==0
    supported = scene.copy()
    cv2.rectangle(supported, (77, 119), (110, 140), (113, 95, 121), -1)
    assert read(supported).below>.8
    assert read(bg) is None
    assert arc.measure(bg, scene, (193., 100., 20.), 20., sphere, True) is None


@pytest.mark.parametrize("case", history.POSITIVE+history.NEGATIVE)
def test_no_pixels_no_separation(case):
    direct = arc.baseline.Observer()
    check = arc.Follow()
    for obs in history.challenge(case, .22, .032, .25):
        estimate, flags, info = check.read(*obs)
        assert estimate == direct.read(*obs).strict and info is None
        assert not any(flags[k] for k in ("side", "arc", "late", "checked", "follow"))


def _sample(stamp, side=True):
    key, size = ("edge_color", (480, 640, 3)) if side else ("wrist_color", (640, 480, 3))
    return dict(stamp=stamp, processed=stamp+.004, ball=None, blade=None,
                native=True, **{key: np.zeros(size, np.uint8)})


def test_bounded_native_rows_require_finished_and_matched_exposures():
    init = _sample(.1), _sample(.1, False)
    watch = buffer.Inspector(.11, *init)
    late = _sample(.3)
    late["edge_color"] = object()  # Access would fail until the image is available.
    first = _sample(.16)
    first["ball"], first["blade"] = (244., 151., 18.), np.array([230., 295.])
    wrist = _sample(.15, False)
    wrist["ball"] = (243., 228., 23.)
    snapshot = dict(table=[first, late], arm=[wrist])
    seen = watch.read(.2, (230., 295., 75.), snapshot)
    assert seen.side == seen.wrist == 1 and not seen.arc
    seen = watch.read(.23, (230., 295., 75.), snapshot)
    assert seen.side == seen.wrist == 0 and not seen.arc
    second = {**_sample(.25), "native": False}
    seen = watch.read(.26, (230., 295., 75.), dict(table=[second], arm=[]))
    assert seen.side==0 and not seen.arc
    with pytest.raises(ValueError, match="later"):
        watch.read(.26, None, snapshot)
    with pytest.raises(ValueError, match="Unordered"):
        watch.read(.27, None, dict(table=[second, first], arm=[]))
    with pytest.raises(ValueError, match="bounded"):
        watch.read(.27, None, dict(table=[second]*13, arm=[]))


@pytest.mark.parametrize("mode", ["future", "preview", "ball", "wrong"])
def test_no_ready_substitution(mode):
    side, wrist = _sample(.1), _sample(.1, False)
    if mode=="future":
        side["processed"] = .2
    if mode=="preview":
        del wrist["wrist_color"]
    if mode=="ball":
        side["ball"] = (1., 2., 3.)
    if mode=="wrong":
        wrist["wrist_color"] = side["edge_color"]
    with pytest.raises(ValueError):
        buffer.Inspector(.11, side, wrist)


def test_size_stress_preserves_non_size_inputs_and_resets():
    def mark(t, y=110.):
        return Frame(t, t+.005, (220., 282.), (220., y, 20.), (138., 170., 25.),
                     t-.001, t+.003, False, None)
    pre = (mark(0.), mark(.03), mark(.06))
    tracker = radius.Radius()
    assert tracker.step(pre)==pre
    falling = mark(.091, 170.)
    seen, = tracker.step((falling,))
    assert replace(seen, ball=falling.ball)==falling
    assert seen.ball[2]==pytest.approx(20.+60.*trial.field.cam.CLOSING)
    late = mark(.20, 200.)
    assert tracker.step((late,))==(late,)
    lost = replace(mark(.22), ball=None)
    next_frame = mark(.25, 245.)
    assert tracker.step((lost, next_frame))==(lost, next_frame)


def test_reproduce_invisible_prefix_and_visible_attachment():
    d = report.read("passive-00-03")["rows"]
    lookup = {report.key(row): row for row in d}
    for case in ("drop", "line", "long", "rear"):
        got = trial.passive(2, .04, case)
        stored = lookup[(2,.04,case)]
        assert got["hashes"] == stored["hashes"]
        assert got["first"] == stored["first"]
        assert got["traces"] == stored["traces"]
    early = lookup[(2,.04,"drop")]["first"]["arc"]
    assert early == lookup[(2,.04,"line")]["different"]
    assert early < lookup[(2,.04,"long")]["different"]
    assert lookup[(2,.04,"rear")]["first"]["arc"] is None


def test_independent_player_matches_shared_branch_and_strict_reference():
    d = report.read("responsive-00-03")["rows"]
    record = next(r for r in d if report.key(r)==(2,.04,"drop"))
    other = trial.responsive(2, .04, "drop", roles=("arc",))
    assert record["results"]["arc"] == other["results"]["arc"]
    p, flags = trial.profile(2, .04)
    motor = trial.field.session.Session(np.load(trial.field.audit.MOTORS["broad"])["weights"])
    result = trial.field.run(p, motor, trial.HeldView(2, "drop", flags))
    del result["decision_ms"]
    stored = record["results"]["strict"]
    assert all(stored[k]==v for k,v in result.items())


def test_offline_snapshot_path_matches_public_delivery():
    sample = adapter.compare(2, .04, "drop")
    assert all(x["matched"]==x["standard"] for x in sample["records"])
    assert any(x["matched"]["arc"] for x in sample["records"])
    saved = report.buffer_summary(report.read("buffer"))
    assert saved["n"]==468 and not saved["mismatch"] and saved["observed"]["follow"]


def test_source_and_metric_pins():
    for filename in ("lock.sha256", "radius.sha256", "history.sha256", "entry.sha256", "loss.sha256", "tilt.sha256", "retreat.sha256"):
        for line in (trial.ROOT/filename).read_text().splitlines():
            digest, path = line.split("  ",1)
            assert sha256(Path(path).read_bytes()).hexdigest()==digest
    optical = report.recorded()["stats"]
    assert optical["n"]==optical["lows"]==8 and optical["enlarged"]==7
    assert optical["wrist"]==30 and optical["frames"]==31


def test_complete_study():
    measured = report.report()
    stored = json.loads((trial.ROOT/"summary.json").read_text())
    assert json.loads(json.dumps({k:v for k,v in measured.items() if k not in ("cost", "seconds")})) == {
        k:v for k,v in stored.items() if k not in ("cost", "seconds")}
    for mode in trial.TEST:
        active = stored["active"]["all"][mode]
        assert active["n"]==active["wait"]+active["timely"]+active["late"]==72
        assert active["n"]==sum(active["distribution"])
        assert all(a>=b for a,b in zip(active["runs"], active["strict"]))
        assert stored["views"]["holds"][mode]["n"]==264
        assert stored["radius"]["active"][mode]["n"]==24
        for line in trial.ALIGNED:
            assert stored["bounds"][line]["n"]==24


def test_historical_repeat():
    from scripts.continual import support_arc_history as prior
    value = report.read("history")
    assert prior.summarize(value["rows"])==value["summary"]
    assert value["summary"]["genuine"]["paired"]==dict(n=23, timely=22)
    assert value["summary"]["genuine"]["cross"]==dict(n=0, timely=0)
    for k, v in value["pins"].items():
        assert sha256((prior.old.ROOT/k).read_bytes()).hexdigest()==v
    assert len(value["rows"])==112 and len(value["cases"])==8
    assert next(r for r in value["cases"] if r["case"]=="shelf")["first"]["cross"]==5


def test_entry_keeps_premature_activations():
    from scripts.continual import support_arc_entry as arrival
    recorded = report.read("entry")
    assert len(recorded["rows"])==24
    assert arrival.summary(recorded["rows"])==recorded["all"]
    for mode in trial.MODES:
        s = recorded["all"][mode]
        assert sum(s[k] for k in ("early", "timely", "late", "miss"))==24
    assert all(r["traces"][arrival.PRE]["now"]==arrival.RELEASE for r in recorded["rows"])


def test_frame_loss_contrast():
    from scripts.continual import support_arc_entry as entry
    prior, recovered = report.read("entry"), report.read("retention")
    paired = report.retained(prior, recovered)
    assert entry.summary(recovered["rows"])==recovered["all"]
    for v in paired.values():
        assert v["after"]==v["before"]+v["gain"]-v["loss"]


def test_unmodified_adapter_matches_whole_arc_court():
    from scripts.continual import support_arc_tilt as tilt
    records = report.read("responsive-00-03")["rows"]
    saved = next(r for r in records if report.key(r)==(2,.04,tilt.presentation(2)))
    assert tilt.responsive(2,.04,False)==saved["results"]["arc"]
    for i in range(trial.N):
        p,_ = tilt.specification(i,.04,False)
        q,_ = tilt.specification(i,.04,True)
        assert set(np.flatnonzero(p!=q)) <= {108,121,122,123}
        assert q[108]>p[108]


def test_observer_input_cleared_after_each_read():
    from scripts.continual.support_arc_feedback import Vision
    from types import SimpleNamespace
    with pytest.raises(ValueError):
        Vision("future")
    model = Vision("arc")
    for now, blade, frames in history.challenge("clear", .22, .032, .25):
        result = model.observe(SimpleNamespace(time=now, blade=blade, frames=frames))
        assert not result.engage and model.images is None


def test_later_withdrawal_retains_observed_failure_as_counterexample():
    from scripts.continual import support_arc_retreat_score as retreat
    scene = next(x for x in report.read("passive-06-09")["rows"]
                 if report.key(x)==(7,.04,"copy"))
    assert scene["first"]["arc"]==5 and retreat.first(scene) is None
    for i in range(0,trial.N,3):
        for row in report.read(f"passive-{i:02d}-{i+3:02d}")["rows"]:
            t = retreat.first(row)
            if t is not None:
                assert row["first"]["arc"]<=t
