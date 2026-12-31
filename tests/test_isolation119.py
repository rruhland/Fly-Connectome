"""Observation contract tests, including the difference between missing and clear."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import isolation119 as base, isolation119_contrast as contrast
from scripts.continual.field_receipts import Frame, Observation
from scripts.continual.release_optics import Image


def sample(stamp, wrist=False, mark=None):
    bgr = np.full((640, 480, 3) if wrist else (480, 640, 3), 144, np.uint8)
    if mark is not None:
        import cv2
        x, y, r = map(round, mark)
        cv2.circle(bgr, (x, y), r, (241, 72, 54), -1)
    return Image(stamp, stamp+.003, bgr)


@pytest.mark.parametrize("measure", [base.measure, contrast.measure])
def test_change_must_be_local(measure):
    pytest.importorskip("cv2")
    a, b = sample(.01), sample(.31, mark=(250, 300, 22))
    assert not measure(a, a, 250, 300, 22).isolated
    assert measure(a, b, 250, 300, 22).isolated
    assert measure(a, b, 38, 300, 22) is None
    b.bgr[239:300, 268:292] = (90, 120, 127)
    assert not measure(a, b, 250, 300, 22).isolated
    # Measurement does not depend on which physical channel names the
    # ball and support colors happen to occupy.
    assert not measure(a, Image(b.stamp, b.processed, b.bgr[:, :, ::-1]), 250, 300, 22).isolated


def test_collinear_streak_and_subtle_support():
    pytest.importorskip("cv2")
    a, b = sample(.01), sample(.31, mark=(250, 300, 22))
    b.bgr[230:295, 239:261] = (194, 108, 99)
    assert not base.measure(a, b, 250, 300, 22).isolated
    assert contrast.measure(a, b, 250, 300, 22).isolated
    b.bgr[235:300, 270:293] = 131
    assert not contrast.measure(a, b, 250, 300, 22).isolated


def test_only_paired_completed_images_in_detector_orientation():
    h = base.History(False)
    packet = SimpleNamespace(stamp=.03, processed=.033, ball=None)
    for image, clock in ((sample(.03), .032), (sample(.031), .05), (sample(.03, True), .04)):
        with pytest.raises(ValueError):
            h.add(clock, [packet], [image])
    h.add(.04, [packet], [sample(.03)])
    with pytest.raises(ValueError):
        h.add(.05, [packet], [sample(.03)])
    h.add(1., [], [])
    assert not h.samples
    repeated = SimpleNamespace(wrist=(210, 225, 22), wrist_repeated=True)
    with pytest.raises(ValueError):
        base.History(True).add(.04, [repeated], [sample(.03, True)])


@pytest.mark.parametrize("observer", [base.Observer, contrast.Observer])
@pytest.mark.parametrize("missing", ["side", "wrist", None])
def test_no_retries_and_no_inferred_images(observer, missing):
    pytest.importorskip("cv2")
    tape = Path("artifacts/cl2111_reversal/hands.json.gz")
    row = next(r for r in json.loads(gzip.decompress(tape.read_bytes()))["rows"]
               if r["height"] == 0 and r["scene"] == "drop" and r["j"] == 2)
    a = observer()
    fired = []
    for r in row["log"]:
        frames = tuple(Frame(**f) for f in r["frames"])
        obs = Observation(r["t"], None, tuple(r["q"]), tuple(r["ref"]), tuple(r["ref"]),
                          None, r["blade"], frames, False, False, True)
        sides, wrists = [], []
        for f in frames:
            if missing != "side":
                sides.append(Image(f.stamp, f.processed, sample(f.stamp, mark=f.ball).bgr))
            if missing != "wrist" and f.wrist and not f.wrist_repeated:
                bgr = sample(f.wrist_stamp, True, mark=f.wrist).bgr
                wrists.append(Image(f.wrist_stamp, f.wrist_processed, bgr))
        a.images = sides, wrists
        if a.observe(obs).engage:
            fired.append(obs.time)
        assert a.images is None
    assert list(a.evidence.turn) == row["fixed"][1]
    assert fired == ([] if missing else [row["trigger"]["time"]])
    later = Observation(r["t"]+.04, None, obs.q, obs.ref, obs.home, None, obs.blade,
                        (), False, False, True)
    assert not a.observe(later).engage
    assert not a.side.samples and not a.wrist.samples


def test_center_agreement_uses_relative_color_and_checks_vertical_changes():
    from scripts.continual.isolation119_core import check
    center = np.tile(np.array([70., -31., -39.]), (100, 1))
    for view in (center, center[:, ::-1]):
        match = check((view, .0), (view*.5, .0))
        assert match["color"] and match["vertical"]
        neutral = view.copy()
        neutral[:40] = 0.
        mismatch = check((view, .0), (neutral, .2))
        assert not mismatch["color"] and not mismatch["vertical"]
        assert not check((view*0., .0), (view*0., .0))["color"]


def test_exterior_patch_may_miss_an_obscured_wrist_center():
    pytest.importorskip("cv2")
    from scripts.continual.isolation119_core import check, features
    a, b = sample(.01), sample(.31, mark=(250, 300, 22))
    first = features(a, b, 250, 300, 22)
    b.bgr[280:320, 245:255] = 200
    assert contrast.measure(a, b, 250, 300, 22).isolated
    assert not check(first, features(a, b, 250, 300, 22))["color"]
