"""Only public synthetic camera clips and logs. No live owner."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.continual import ready_optics134 as eye
from scripts.continual import ready_optics134_build as build, ready_optics134_clip as clip
from scripts.continual.ready_optics134_gaps import ROOT, EXAMPLES, alter, load


def test_first_reversal_needs_the_actual_consuming_read():
    attempt = eye.reader.parse(load())
    stream, stop = eye.watches(attempt)
    assert stop is None and len(stream) == 53
    assert eye.scan(stream[:19])[0].turn is None
    short, events = eye.scan(stream[:20])
    long, _ = eye.scan(stream)
    assert short.turn == long.turn and short.turn[0] == stream[19].time
    assert len(events) == 1
    assert events[0]["wrist"] < stream[19].frames[-1].wrist_stamp
    # Receipt validity gates later observations only.
    invalid = replace(attempt.steps[18].receipt, valid=False)
    interrupted = replace(attempt, steps=(*attempt.steps[:18], replace(attempt.steps[18], receipt=invalid),
                                           *attempt.steps[19:]))
    reduced, stop = eye.watches(interrupted)
    assert stop == 20 and len(reduced) == 19 and eye.scan(reduced)[0].turn is None


def test_demo_public_clock_and_image_slots():
    with ZipFile(ROOT/"demo.zip") as z:
        outcome = eye.review(load(), z, pixels=True)
    assert outcome == json.loads((ROOT/"demo-images.json").read_bytes())
    assert outcome["wrist_reused"] == 3 and outcome["wrist_unique"] == 38
    e, = outcome["events"]
    assert e["time_ms"] == 0 and e["side_ms"] < e["side_done_ms"] <= 0
    assert e["wrist_ms"] == -58.324 and e["read"] == 20
    assert e["image"]["result"] == "seen"
    assert e["image"]["slots"]["side"] == {"reference_ms": -328.8117, "sample_ms": -42.6651}
    assert outcome["timing_ms"]["acknowledgment"] == 21.035
    assert outcome["timing_ms"]["first_encoder_difference"] == 100.35
    assert not outcome["timeline"][-1]["examined"]  # terminal feedback
    assert "clearance" in outcome["notice"]


@pytest.mark.parametrize("mode", ["absent", "missing", "offset"])
def test_missing_frame_never_replaced_by_neighbor(mode):
    with ZipFile(BytesIO(alter(mode))) as z:
        out = eye.review(load(), z, pixels=True)
    e, = out["events"]
    assert e["read"] == 20 and e["image"]["result"] == "unavailable"
    assert e["image"]["reason"] == "Missing wrist image"


@pytest.mark.parametrize("mode", ["activation", "order", "extra"])
def test_wrong_clip_rejected(mode):
    with ZipFile(BytesIO(alter(mode))) as z, pytest.raises(ValueError):
        eye.review(load(), z)


def test_archive_substitution_and_registration_abstention():
    d = load()
    d.pop("table_transforms")
    with ZipFile(ROOT/"demo.zip") as z:
        out = eye.review(d, z, pixels=True)
    assert out["events"][0]["image"]["reason"] == "Missing table registration"
    # Archive pixels cannot replace a wrist mark the original process missed.
    for marks in d["marks"]:
        marks[2] = None
    d["onset"]["wrist"] = [None]*len(d["marks"])
    with ZipFile(ROOT/"demo.zip") as z:
        out = eye.review(d, z, pixels=True)
    assert out["events"] == [] and out["reversal"] == "No fresh wrist marks"


def test_unavailable_time_and_malformed_registration():
    d = load()
    d["table_processing"][0][1] = d["samples"][0]["sampled"]+.001
    with pytest.raises(ValueError):
        eye.review(d)
    d = load()
    d["table_transforms"][0][1][0][0] = float("nan")
    with ZipFile(ROOT/"demo.zip") as z, pytest.raises(ValueError):
        eye.review(d, z)
    d = load()
    d["table_transforms"].append(d["table_transforms"][-1])
    with ZipFile(ROOT/"demo.zip") as z, pytest.raises(ValueError):
        eye.review(d, z)


def test_orientation_and_single_table_translation():
    import cv2
    src = np.zeros((480,640,3), np.uint8)
    src[38:45, 98:105] = 255
    ok, raw = cv2.imencode(".jpg", src)
    assert ok
    content = raw.tobytes()
    assert clip.geometry(content) == (480,640)
    with pytest.raises(ValueError):
        clip.decode(content, "wrist", None)
    for matrix in (((1.,0.,32.),(0.,1.,10.)), ((1.,0.,32.),(0.,1.,10.),(0.,0.,1.))):
        mapped = clip.decode(content, "table", matrix)
        assert mapped[50,132].min() > 225
        assert max(mapped[40,100].max(), mapped[60,164].max()) < 30
    with pytest.raises(clip.Unavailable):
        clip.decode(content, "table", ((1.,0.,1.), (1.,0.,1.)))
    with pytest.raises(ValueError):
        clip.geometry(b"\xff\xd8\xff\xd9")


def test_previous_action_changes_interpretation():
    for path in EXAMPLES:
        data = eye.review(eye.reader.load(path))
        turns = [e for e in data["events"] if e["kind"] == "reversal"]
        assert len(turns) == 1
        assert turns[0]["status"] == "after changed write" and turns[0]["until_ack_ms"] < 0


def test_standalone_app_and_plain_paths(tmp_path):
    app = ROOT/build.APP
    with ZipFile(app) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert set(z.namelist()) == set(manifest)|{"manifest.json"}
        assert all(sha256(z.read(k)).hexdigest() == v for k,v in manifest.items())
        assert b"class Actor" not in z.read("edge/field_proof129_dual.py")
        assert b"def page(" not in z.read("edge/clear_release97_review.py")
    cmd = [sys.executable, "-I", "-S", "-B", str(app.resolve())]
    data = json.loads(subprocess.check_output([*cmd, "demo", "--json"], cwd=tmp_path))
    assert data == json.loads((ROOT/"demo-marks.json").read_bytes())
    assert not list(tmp_path.iterdir())
    (tmp_path/"linked.json").symlink_to((ROOT/"demo.json").resolve())
    for name in ("linked.json", "../demo.json", "CON.json", "/tmp/demo.json", "https://example.invalid/f.json"):
        outcome = subprocess.run([*cmd, "review", name], cwd=tmp_path, capture_output=True)
        assert outcome.returncode and not outcome.stdout and name.encode() not in outcome.stderr
    result = subprocess.run([*cmd, "demo", "--images"], cwd=tmp_path, capture_output=True)
    assert result.returncode and b"Omit --images" in result.stderr
    assert {p.name for p in tmp_path.iterdir()} == {"linked.json"}


def test_pinned_reproduction_and_supported_mistakes():
    counts = json.loads((ROOT/"numeric.json").read_bytes())
    assert counts["hands-fast"]["turns"] == 5
    assert sum(r.get("missing_wrist_turns",0) for r in counts.values()) == 0
    for k in ("cl2111", "cl2130"):
        assert sum(v["turns"] for name,v in counts.items() if name.startswith(k)) == 159
    images = json.loads((ROOT/"images.json").read_bytes())["totals"]
    assert images["same_first"] == 30 and images["changed_values"] == 30
    assert images["inactive"] == 2 and images["changed_verdicts"] == 0
