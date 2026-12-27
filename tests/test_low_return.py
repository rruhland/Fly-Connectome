"""CL1910. Check prefix causality, opportunity accounting and independent lessons."""
from dataclasses import asdict
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import low_return as actor, low_return_panel as panel


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def donor(i):
    r, = read(Path(f"artifacts/cl1909_motion_return/rehearsal/active-{i}.json.gz"))
    return r


def test_no_use_before_first_lesson():
    m = actor.Memory()
    r = actor.Request(8,.40,.50,.53,.052,True)
    assert set(m.predict(r,.02,.04).values())=={r.original}
    assert set(m.shifts(r,.02,.04).values())=={0.}
    assert m.update([],r) is None and m.errors==[]
    assert m.predict(None,.02,.04)=={}


def test_signed_host_error_and_controls():
    m = actor.Memory([.016,.020,.030])
    r = actor.Request(8,.40,.50,.53,.052,True)
    y = m.predict(r,.02,.04)
    assert tuple(y)==actor.ROLES
    assert y["carry"]==pytest.approx(.53+.04-.052+.022)
    assert y["latest"]==pytest.approx(.53+.04-.052+.030)
    assert y["frozen"]==pytest.approx(.53+.04-.052+.016)
    assert y["fixed"]==pytest.approx(.53+.022)
    assert y["shift"]==pytest.approx(.54)
    d = m.shifts(r,.02,.04)
    assert d["base"]==0 and d["carry"]==d["shift"]==1.
    assert d["revision"]==pytest.approx(.9)
    assert max(map(abs,d.values()))<=1.
    assert m.errors==[.016,.020,.030]


def test_observer_reproduces_prefix_without_future_or_contact_log():
    record = donor(1)
    req = panel.request(record)
    before = [{k:t[k] for k in ("started","stopped","obs","encoder","choice","effect")}
              for t in record["trace"] if t["obs"]["now"]<=req.at]
    frames = [d for d in record["detections"] if d["gate"]["read"]<=req.at]
    assert actor.request(before,frames)==req
    assert actor.request(before[:-1],frames) is None
    assert actor.observe(frames,req) is None
    assert actor.observe(record["detections"],req) is not None
    assert actor.observe(record["detections"],None) is None


def test_two_lows_required_and_outlier_bounded(monkeypatch):
    r = actor.Request(7,.20,.25,.28,.05,True)
    monkeypatch.setattr(actor.arc_credit,"lows",lambda f:[50.])
    assert actor.observe([],r) is None
    monkeypatch.setattr(actor.arc_credit,"lows",lambda f:[50.,355.])
    assert actor.observe([],r)==pytest.approx(.035)
    monkeypatch.setattr(actor.arc_credit,"lows",lambda f:[50.,525.])
    assert actor.observe([],r)==.1


def test_constant_policy_only_uses_earlier_experiment():
    fixed = json.loads(panel.FIXED.read_bytes())
    assert fixed["n"]==38
    assert all(p==str(panel.PLAN) or p.startswith("artifacts/cl1904_shaft_clock/")
               for p in fixed["pins"])
    assert panel.calibrate()==(fixed["mean"],fixed["shift"])


def test_all_responsive_lessons_reconstruct_without_privileged_feedback():
    archive = read(panel.RESULT)
    fixed = json.loads(panel.FIXED.read_bytes())
    assert archive["holds"]==[190925,190926]
    assert len(archive["rows"])==24
    for i,record in enumerate(archive["rows"]):
        if i%6==0:
            memory = actor.Memory()
        film = donor(i)
        req = panel.request(film)
        assert (asdict(req) if req else None)==record["request"]
        change = memory.shifts(req,fixed["mean"],fixed["shift"])["carry"]
        assert record["live"]["shifts"]["carry"]==change
        if change:
            original = film
            film, = read(panel.path(i))
            panel.prefix(original,film,req)
        else:
            np.testing.assert_array_equal(record["base"]["pitch"],record["responsive"]["pitch"])
        assert memory.update(film["detections"],req)==record["live"]["lesson"]


def test_profile_and_counts():
    rows = read(panel.RESULT)["rows"]
    summary = json.loads((panel.ROOT/"summary.json").read_bytes())
    for k,s in summary["mechanics"].items():
        assert s["n"]==s["all_shifts"][6]==sum(r[k]["n"] for r in rows)
        assert s["high"]==s["high_shifts"][6]==sum(r[k]["high"] for r in rows)
        assert s["floor"]==sum(min(r[k]["shifts"]) for r in rows)
        assert s["strong"]==sum(min(r[k]["upper"]) for r in rows)


def test_reproduced_cl1909_controls():
    from scripts.continual import low_return_audit as audit
    donor_result = panel.ROOT.parent/"cl1909_motion_return"/"results.json.gz"
    rows = read(panel.RESULT)["rows"]
    audit.verify(rows,read(donor_result))
    changed = [r for r in rows if r["first_command"] is not None]
    recorded = json.loads((panel.ROOT/"audit.json").read_bytes())
    assert recorded["changed"]==len(changed)
    assert recorded["outcomes"]["responsive"]==audit.impact(changed,"responsive")
