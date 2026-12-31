"""Independent external timing evidence must never be inferred from replay."""
import gzip
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import clear_release97_review as review

ROOT = Path("artifacts/cl2097_clear_release")
APP = ROOT/"clear-release.pyz"


def example():
    with ZipFile(APP) as z:
        return json.loads(z.read("demo.json")), z.read("demo.zip")


def run(directory, *args):
    return subprocess.run([sys.executable, "-I", "-S", "-B", str(APP.resolve()), *args],
                          cwd=directory, text=True, capture_output=True)


def test_isolated_demo_and_local_match(tmp_path):
    record, clip = example()
    (tmp_path/"test.json").write_text(json.dumps(record))
    (tmp_path/"test.zip").write_bytes(clip)
    demo = run(tmp_path, "demo", "--json")
    local = run(tmp_path, "review", "test.json", "--clip", "test.zip", "--json")
    assert local.returncode == demo.returncode == 0
    assert local.stdout == demo.stdout == (ROOT/"demo.json").read_text()
    assert {p.name for p in tmp_path.iterdir()} == {"test.json", "test.zip"}


def test_page_is_private_and_exclusive(tmp_path):
    result = run(tmp_path, "demo", "--page", "local.html")
    assert result.returncode == 0
    html = (tmp_path/"local.html").read_text()
    assert "default-src 'none'" in html and "data:image/jpeg" in html and "/*PAYLOAD*/" not in html
    assert not any(key in html for key in ("initial_memory", '"home"', '"exchanges"', "https://"))
    assert run(tmp_path, "demo", "--page", "local.html").returncode != 0
    assert (tmp_path/"local.html").read_text() == html


@pytest.mark.parametrize("name", ["../test.json", "/tmp/test.json", "NUL.json", "C:foo.json"])
def test_no_path_names(name):
    with pytest.raises(ValueError):
        review.local(name, "json")


def test_separate_event_and_actual_read():
    record, _ = example()
    active = record["active"]
    signal = review.timing(record)["reported_event"]
    assert signal == {"status": "No independent event supplied"}
    delivered = review.timing(record, active+.001)["reported_event"]
    assert delivered["received_ms"] == 1. and delivered["read_ms"] > 1.
    assert review.timing(record, active)["reported_event"]["read_ms"] == 0.
    for bad in (True, float("inf"), record["exchanges"][-1]["ack"]+1):
        with pytest.raises(ValueError):
            review.timing(record, bad)


def test_never_report_substituted_motion_as_measured():
    record, _ = example()
    assert review.timing(record)["encoder_ms"] is not None
    record["substitutions"] = [{"sampled": record["active"], "axes": [2], "estimates": [0.]}]
    row = review.timing(record)
    assert row["encoder_ms"] is None and "encoder substitution" in row["issues"]


def test_no_future_receipts_or_unavailable_frames():
    record, _ = example()
    record["exchanges"][-1]["ack"] = record["exchanges"][-1]["sampled"]-1
    with pytest.raises(ValueError):
        review.timing(record)
    record, _ = example()
    record["table_processing"][1][1] = record["samples"][1]["sampled"]+.0001
    with pytest.raises(ValueError):
        review.timing(record)


@pytest.mark.parametrize("bad", ["activation", "repeated", "key", "extra", "no_match"])
def test_reject_wrong_pairings(bad):
    record, clip = example()
    with ZipFile(BytesIO(clip)) as z:
        items = {k: z.read(k) for k in z.namelist()}
    meta = json.loads(items["frames.json"])
    if bad == "activation":
        meta["active"] += 1.e-8
    if bad == "repeated":
        meta["wrist"][2]["stamp"] = meta["wrist"][1]["stamp"]
    if bad == "key":
        meta["table"][0]["key"] = "../frame.jpg"
    if bad == "extra":
        items["unexpected"] = b"no"
    if bad == "no_match":
        for t in meta["table"]:
            t["stamp"] += 1.e-7
    items["frames.json"] = json.dumps(meta)
    data = BytesIO()
    with ZipFile(data, "w") as z:
        for k, v in items.items():
            z.writestr(k, v)
    with ZipFile(data) as z, pytest.raises(ValueError):
        review.cameras(record, z)


def test_original_trace_and_still_controls():
    saved = json.load(gzip.open(ROOT/"mjpg-0.json.gz"))
    reference = json.load(gzip.open(ROOT.parent/"cl2092_ready_clock"/"mjpg-0.json.gz"))
    for a, b in zip(saved["groups"]["ordinary"], reference["groups"]["ready"], strict=True):
        assert a["record"] == b["record"] and a["dense_hash"] == b["dense_hash"]
    for key, group in saved["scenes"].items():
        assert len(group) == 8
        for row in group:
            seen = row["triggered"]
            assert seen["missing"] is None and seen["depart_missing"] is None
            assert seen["departure"] is not None
            assert (seen["early"] is None) == (seen["late"] is None) == (key != "carry")


def test_delayed_motion_is_recomputed_from_new_observation():
    from scripts.continual import clear_release97 as study
    from scripts.continual.ready_clock92_panel import settings, sim
    row = json.load(gzip.open(ROOT/"mjpg-0.json.gz"))["groups"]["late"][0]
    record = row["record"]
    reads = row["received_read"]
    assert record["exchanges"][reads-1]["sampled"] < .20 <= record["exchanges"][reads]["sampled"]
    audit = study.review(record, settings(), study.clock.Curve(), False, reads)
    sim.verify(audit)
    assert any(p.confirm for p in audit.proposals[:reads])
    assert not any(p.enabled or any(p.change) for p in audit.proposals[:reads])
    i = next(i for i, p in enumerate(audit.proposals) if p.enabled)
    assert audit.proposals[i].cue.stamp == audit.attempt.steps[i].observation.frames[-1].stamp
    assert i >= reads
    # Withhold even a highly plausible independent signal. No earlier proposal survives.
    unarmed = study.review(record, settings(), study.clock.Curve(), True, None)
    assert not any(p.enabled or any(p.change) for p in unarmed.proposals)
    assert unarmed.memory.count == 0


def test_late_comparison_replays_prefix_and_counts_every_offer():
    from scripts.continual.clear_release97_follow import differences
    from scripts.continual.clear_release97_score import power
    report = json.loads((ROOT/"followup.json").read_bytes())
    for mode, n in (("proxy", 8), ("mjpg", 2)):
        rows, changes = [], []
        for i in range(n):
            a = json.load(gzip.open(ROOT/f"{mode}-{i}.json.gz"))["groups"]["late"]
            b = json.load(gzip.open(ROOT/f"late-frozen-{mode}-{i}.json.gz"))
            assert a[0]["record"] == b[0]["record"]
            for j, (x, y) in enumerate(zip(a, b, strict=True)):
                assert y["before"]["count"] == y["after"]["count"] == 0
                if d := differences(x, y):
                    changes.append(dict(d, room=i, offer=j))
                rows.append(dict(y, first_power=False, both=False, updated=0))
        assert len(rows) == n*8
        assert changes == report[mode]["changes"]
        assert power(rows)["reaches"] == report[mode]["frozen"]["all"]["reaches"]
