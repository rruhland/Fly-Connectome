import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.continual import ready_mirror as analysis, ready_mirror_cli as cli
from scripts.continual.ready_mirror_build import ROOT,APP,EXAMPLES,check,study

PROGRAM=(ROOT/APP).resolve()
SAMPLES=[(EXAMPLES/f"{i:03}.json").resolve() for i in range(1,4)]


def invoke(home,*args,valid=True):
    before={p.name for p in home.iterdir()}
    r=subprocess.run([sys.executable,"-I","-B","-S",str(PROGRAM),*args],cwd=home,
                     text=True,capture_output=True)
    if valid:
        assert r.returncode==0,r.stderr
        return r.stdout
    assert r.returncode==2 and not r.stdout
    assert {p.name for p in home.iterdir()}==before
    return r.stderr


def test_independent_scores(tmp_path):
    data=json.loads(invoke(tmp_path,"demo","--json"))
    check(json.loads(study.REPORT.read_bytes()),data)
    assert not list(tmp_path.iterdir())
    assert data["trials"][0]["summary"]["learned"]==data["trials"][0]["summary"]["fixed"]


def test_synthetic_explicit_no_paths_or_absolute_times(tmp_path):
    j=json.loads(invoke(tmp_path,"review",*SAMPLES,"--json","--html","run.html"))
    text=(tmp_path/"run.html").read_text()
    assert j["source"]=="Synthetic Ready examples"
    assert j["updates"]==2
    assert j["trials"][-1]["learned_for_next"] is False
    for key in (str(EXAMPLES),"2592099.5",'script src=', '"home":','"issued":','"q":','"ack":'):
        assert key not in text
    assert "connect-src 'none'" in text


def test_no_overwrite_or_wrong_suffix(tmp_path):
    (tmp_path/"mine.html").write_text("keep me")
    invoke(tmp_path,"demo","--html","mine.html",valid=False)
    assert (tmp_path/"mine.html").read_text()=="keep me"
    invoke(tmp_path,"demo","--html","x.json",valid=False)


def test_no_future_or_interrupted_information_enters_prediction():
    weights,_,_=cli.bundle(PROGRAM)
    u,v,_=analysis.local(SAMPLES)
    trial=analysis.Mirror(weights)
    changed=deepcopy(u.samples)
    altered=replace(u,samples=tuple((*r[:4],(8.,7.,3.)) for r in changed))
    report=trial.review(replace(altered,allow=False))
    assert trial.learned==0
    assert trial.review(v)==analysis.Mirror(weights).review(v)
    baseline=analysis.Mirror(weights).review(u)
    for a,b in zip(baseline["rows"],report["rows"],strict=True):
        assert a["learned"]==b["learned"] and a["delay"]==b["delay"]
    assert baseline["summary"]["learned"]!=report["summary"]["learned"]


def test_missing_measurement_and_late_ack_never_learn():
    m=analysis.Mirror([[0.]*9]*3)
    assert not m.review(analysis.Tape((),False,"inactive"))["learned_for_next"]
    vec=(0.,0.,1.)
    t=analysis.Tape(((0.,.038,vec,.042,vec),(.042,.05,vec,.075,vec)),True,"test")
    r=m.review(t)
    assert r["late"]==1 and r["summary"]["n"]==1 and m.learned==0


def test_optional_report_escapes_content():
    doc=cli.html({"note":"</script>☁"},"<script>__SO101_DATA__</script>")
    assert doc.count("</script>")==1


def test_damaged_or_out_of_order_record_creates_no_report(tmp_path):
    source=json.loads(SAMPLES[0].read_text())
    private=tmp_path/"private-example-2389.json"
    source["exchanges"][3]["q"][1]=20.
    private.write_text(json.dumps(source))
    assert private.name not in invoke(tmp_path,"review",private,"--html","x.html",valid=False)
    invoke(tmp_path,"review",SAMPLES[1],SAMPLES[0],"--html","x.html",valid=False)
    invoke(tmp_path,"review",SAMPLES[0],SAMPLES[0],valid=False)
    source=json.loads(SAMPLES[-1].read_text())
    source.pop("synthetic")
    private.write_text(json.dumps(source))
    invoke(tmp_path,"review",SAMPLES[0],private,valid=False)
    invoke(tmp_path,"review",valid=False)
    invoke(tmp_path,"demo",SAMPLES[0],valid=False)


def test_dry_run_of_same_input_without_simulation_flag(tmp_path):
    a=tmp_path/"t.json"
    src=json.loads(SAMPLES[0].read_text())
    src.pop("synthetic")
    a.write_text(json.dumps(src))
    r=json.loads(invoke(tmp_path,"review",a,"--json"))
    assert r["source"]=="Local Ready session"
    assert r["updates"]==1
    assert r["summary"]["n"]==56
