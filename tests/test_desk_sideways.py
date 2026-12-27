"""CL1768. Causal forecasts, robustness and isolated numeric report."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import desk_sideways as study, desk_sideways_ready as reader
from scripts.continual.drift_evidence import Series
from scripts.continual.drift_evidence_score import desk

ROOT = Path("artifacts/cl1768_desk_sideways")


def example():
    with ZipFile(ROOT/"desk-sideways.zip") as z:
        assert z.read("desk_sideways_ready.py")==Path(reader.__file__).read_bytes()
        return json.loads(z.read("simulated.json"))


def test_prefixes_and_masked_labels():
    cases = list(desk({}))
    for _,series in cases:
        for stage,cue in study.observe(series).items():
            n = sum(f.read<=cue.read for f in series.frames)
            prefix = Series(series.frames[:n],series.x[:n])
            assert study.observe(prefix)[stage] == cue
    results = list(study.stream(cases))
    skipped = results[1]
    assert skipped["raw"] and skipped["kept"] is None
    a, b = skipped["stage"]["rise"], results[2]["stage"]["rise"]
    assert a["n"] == b["n"] == 1
    assert a["values"]["mean"] == b["values"]["mean"] == results[0]["kept"]["y"]


def test_unconfirmed_and_early_labels_cannot_teach():
    c = study.observe(next(desk({}))[1])["rise"]
    memory = study.Memory()
    e = dict(y=2.,stamp=c.read,confirm=c.read+1,accepted=True)
    memory.learn(c,e)
    assert memory.history == []
    with pytest.raises(ValueError):
        memory.learn(c, dict(e,stamp=c.read+2))
    with pytest.raises(ValueError):
        memory.learn(c, dict(e,stamp=c.read+.5,accepted=False))
    v = memory.predict(c)["values"]
    assert v["learn"] == v["frozen"]


def test_ridge_and_extrema():
    import numpy as np
    history = [(1., .5, .6), (-1., .75, .1), (0., -1., -.2), (-2., 1., -1.)]
    memory = study.Memory(history)
    x,u,y = np.array(history).T
    a = np.column_stack((x-x.mean(), u-u.mean()))
    w = np.linalg.solve(a.T@a+4*np.eye(2),a.T@(y-y.mean())+4.)
    series = next(desk({}))[1]
    for stage,c in study.observe(series).items():
        p = memory.predict(c)
        assert p["coef"] == pytest.approx(w)
        assert p["values"]["learn"] == pytest.approx(y.mean()+w@[c.x-x.mean(),c.u-u.mean()])
        changes = []
        for d,first,last in product([-study.SHEAR,study.SHEAR],[-.1,.1],[-.1,.1]):
            s = deepcopy(series)
            i,j = c.slots[0],c.slots[-1]
            if i!=j:
                s.x[i] += first+d*s.frames[i].gap
            s.x[j] += last+d*s.frames[j].gap
            q = memory.predict(study.observe(s)[stage])
            changes.append(q["values"]["learn"]-p["values"]["learn"])
        assert [min(changes),max(changes)] == pytest.approx([-p["range"],p["range"]])


def test_mirror_and_translation():
    rec = example()
    a = reader.inspect(rec)
    mirror = deepcopy(rec)
    for marks in mirror["marks"]:
        for v in marks[:2]:
            if v:
                v[0] = 640-v[0]
    mirror["survey"]["blade"][0] = 640-mirror["survey"]["blade"][0]
    b = reader.inspect(mirror)
    assert b["target"]["offset"] == pytest.approx(-a["target"]["offset"])
    for key,p in a["forecast"].items():
        assert b["forecast"][key]["offset"] == pytest.approx(-p["offset"])
        assert b["forecast"][key]["wide"] == pytest.approx(p["wide"])
    for s,marks in zip(rec["samples"],rec["marks"]):
        if s["sampled"]>=rec["active"]:
            for v in marks[:2]:
                if v:
                    v[0]+=12.
    assert reader.inspect(rec)["target"]["offset"] == pytest.approx(a["target"]["offset"])


def test_missing_masks_and_times():
    rec = example()
    for s in rec["samples"]:
        s["point"] = [0.,0.,0.] if s["sampled"]<=rec["active"] else None
    r = reader.inspect(rec)
    assert r["point_check"] and r["forecast"]["grant"]
    assert not r["forecast"]["rise"] and not r["target"]
    assert "lead unknown" in "\n".join(reader.explain(1,r))
    rec["samples"][0]["sampled"] = rec["samples"][0]["stamp"]-.01
    with pytest.raises(ValueError):
        reader.inspect(rec)


def test_empty_held_or_late_processing():
    rec = example()
    bad = deepcopy(rec)
    t = bad["samples"][0]
    bad["table_processing"] = [[t["stamp"],t["sampled"]+.1,True]]
    with pytest.raises(ValueError):
        reader.inspect(bad)
    for s,m in zip(rec["samples"],rec["marks"],strict=True):
        if s["sampled"] < rec["active"]:
            m[0] = None
    assert reader.inspect(rec)["scale_px"] is None


def test_independent_report(tmp_path):
    with ZipFile(ROOT/"desk-sideways.zip") as z:
        z.extractall(tmp_path)
    bad = tmp_path/"bad.json"
    bad.write_text("private text")
    args = [sys.executable,"-I","-B","desk_sideways_ready.py",".","--json"]
    before = sorted(tmp_path.iterdir())
    run = subprocess.run(args,cwd=tmp_path,capture_output=True,text=True)
    assert sorted(tmp_path.iterdir()) == before
    assert run.returncode==1 and "private" not in run.stdout+run.stderr
    payload = json.loads(run.stdout)
    assert payload["summary"]["files"]==3 and payload["summary"]["labeled"]==1
    assert payload["drops"][0] is None
    assert payload["drops"][1]["target"] is None
    assert payload["drops"][2]["target"]["offset"] < 0
