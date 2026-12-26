from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

from scripts.continual import renew_stream as reader, renew_stream_score as score


def records():
    from scripts.continual.ready_feedback_score import convert
    with gzip.open(score.SOURCE/"cl1434/vision/local/part-1.json.gz") as f:
        return [convert(r) for r in json.load(f)[:2]]


def test_clock_counts_only_supported_crossings_and_tracks_new_approaches():
    clock = reader.Clock()
    history = [(j/30,None) for j in range(10)]
    clock.read(.05,(.10,2),history[:2])
    clock.read(.20,(.25,1),history[:7])
    assert clock.count==1 and clock.deadline(.25) is None
    clock.read(.30,(.45,1.2),history)
    assert clock.count==2 and clock.deadline(.44) is None
    at = clock.deadline(.45)
    assert at["h"]==at["p"]==pytest.approx(1.2*60/9.81)
    clock.read(.5,(.70,3.),[(j/30,None) for j in range(16)])
    assert clock.count==3
    assert clock.deadline(.50)["h"]==pytest.approx(6.)
    assert clock.deadline(.70)["h"]==12
    clock.read(.71,(.72,.1),history)
    assert clock.deadline(.72)["h"]==3


def test_expiry_prefers_observations_and_duplicate_remains_rejected():
    a,b = records()
    session = reader.Session()
    baseline = session.replay(a)
    assert any("renewed" in p for p in baseline["proposals"])
    prior = json.loads(json.dumps(session.arm.save()))
    restarted = reader.Session(prior)
    with pytest.raises(ValueError, match="Repeated activation"):
        restarted.replay(a)
    assert restarted.arm.save()==prior and restarted.end is None
    assert restarted.replay(b)==session.replay(b)
    assert session.arm.save()==restarted.arm.save()
    masked = deepcopy(a)
    for s,m in zip(masked["samples"],masked["marks"],strict=True):
        if s["sampled"]>a["active"]+.2:
            m[1]=None
    r = reader.Session().replay(masked)
    assert r["expired"] and r["proposals"][-1]["ms"]<=320
    assert baseline["proposals"][:5]==r["proposals"][:5]


def test_interrupted_record_leaves_no_lesson():
    a,_ = records()
    s = reader.Session()
    prior = s.arm.save()
    for failure in ("order","gap","reference","demo"):
        corrupt = deepcopy(a)
        if failure=="order":
            corrupt["samples"][-1]["stamp"]+=2
        elif failure=="gap":
            corrupt["exchanges"][-1]["sampled"]+=.1
        elif failure=="reference":
            corrupt["exchanges"][-1]["ref"][1]+=.01
        else:
            corrupt["summary"]["demo"]=True
        with pytest.raises(ValueError):
            s.replay(corrupt)
        assert s.end is None and s.arm.save()==prior


def test_cli_no_overwrite(tmp_path,monkeypatch,capsys):
    a,_ = records()
    folder = tmp_path/"samples"
    folder.mkdir()
    (folder/"a.json").write_text(json.dumps(a))
    state = tmp_path/"arm.json"
    monkeypatch.setattr(sys,"argv",["renew_stream",str(folder),"--save",str(state),"--json"])
    reader.main()
    assert json.loads(capsys.readouterr().out)["notice"]==reader.NOTICE
    before = state.read_bytes()
    with pytest.raises(SystemExit):
        reader.main()
    assert before==state.read_bytes()


def test_pinned_coverage():
    saved = json.loads((score.ROOT/"results.json").read_text())
    for name,pin in saved["pins"].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==pin
    for panel,rows in saved["rows"].items():
        stats = score.describe(rows)
        assert stats==saved["stats"][panel]
        assert stats["late"]["same"]==stats["late"]["n"]>0
        assert stats["early"]["renewed"]==stats["extra"]==stats["missing"]==0
        assert stats["all"]["max_step"]<=8 and stats["all"]["max_position"]<=34
