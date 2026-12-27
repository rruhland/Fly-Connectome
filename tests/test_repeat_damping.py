from pathlib import Path
import gzip
import json

import pytest
import numpy as np

from scripts.continual import repeat_damping_memory as actor, repeat_damping_report as analysis

ROOT = Path("artifacts/cl1902_repeat_damping")


def test_prior_chronology():
    a,b = actor.Correction(), actor.Correction()
    cue = dict(nominal=49.)
    assert a.before(None,b) is None
    assert set(a.before(cue,b)["values"].values())=={49.}
    a.observe(None,67.)
    a.observe(cue,None)
    assert not a.errors
    first = a.before(cue,b)
    a.observe(cue,67.)
    assert first["values"]["carry"]==49.
    assert a.before(cue,b)["values"]["carry"]==58.
    assert b.before(cue,a)["values"]["carry"]==49.
    assert b.before(cue,a)["values"]["foreign"]==58.
    a.observe(cue,999.)
    assert a.errors==[18.,40.]
    now = a.before(cue,b)
    assert now["values"]["first"]==67.
    assert now["values"]["latest"]==89.
    assert now["scale"]["reverse"]==0. and now["scale"]["carry"]==1.


@pytest.mark.parametrize("height",[float("nan"),0.,-4.,float("inf")])
def test_malformed_camera_label(height):
    with pytest.raises(ValueError):
        actor.Correction().observe(dict(nominal=55.),height)


def test_timely():
    row = dict(deadline=1.,forecast={},when=.35,base=dict(hits=[[0.]*5,[.05,.07,0.,.36,0.]]))
    assert analysis.target(row)==pytest.approx(70.)
    assert analysis.target(dict(row,when=.36)) is None
    assert analysis.target(dict(row,deadline=.36)) is None
    assert analysis.target(dict(row,forecast=None)) is None


def archive():
    return json.loads(gzip.decompress(analysis.RESULT.read_bytes()))


def test_history_order_and_missing_feedback():
    d = archive()
    for name,rows in d["rows"].items():
        for i,t in enumerate(rows):
            assert t["seed"]==190201+i
            swap = name.endswith("first") and i%6 in (2,3)
            expected = "speed" if name.startswith("speed")^swap else "constant"
            assert t["panel"]==expected
            if t["forecast"]:
                assert t["forecast"]["count"]==sum(r["lesson"] is not None for r in rows[i-i%6:i])
            for role in actor.ROLES:
                a = t[role]
                assert min(a["shifts"])==a["floor"] and a["n"]==a["shifts"][6]
                if role!="base" and a["first"] is not None:
                    assert a["first"]>=t["start"]+t["cue"]["index"]+1
                if i%6==0 and role not in ("base","full"):
                    assert a["pitch"]==t["nominal"]["pitch"]
    assert len(d["proofs"])==26 and not any(v["removed"] for r in d["proofs"] for v in r)


def test_first_contact_agreement():
    d = archive()
    for a,b in zip(d["rows"]["constant"],d["rows"]["speed"],strict=True):
        assert a["state"]==b["state"]
        assert all(c["coefficient"]==.62 for c in a["impulses"])
        np.testing.assert_allclose(np.asarray(a["base"]["hits"][0])[[0,2,3,4]],
                                   np.asarray(b["base"]["hits"][0])[[0,2,3,4]],atol=1.e-8,rtol=0)
        for name,t in (("constant",a),("speed",b)):
            f = ROOT/name/f'active-{t["i"]}.json.gz'
            raw, = json.loads(gzip.decompress(f.read_bytes()))
            np.testing.assert_allclose(raw["prefix"]["origin"],np.asarray(t["params"])[110:115]*(360/4096))


def test_grade_recomputes():
    d = archive()
    s = json.loads(analysis.REPORT.read_text())
    for k,rows in d["rows"].items():
        report = analysis.analyze(rows)
        assert json.loads(json.dumps(report,default=lambda a:a.tolist()))==s["report"][k]
    assert s["pairs"]["0"]["n"]==24
