import gzip
import json
from pathlib import Path

from scripts.continual import arc_choice as motor, arc_bounds as rule


def lesson(n,end):
    return motor.Lesson(n,end,None,None,None,None)


def target(a,b):
    return rule.target(dict(landing=a,governed=b))


def test_missing_lower_prefix_does_not_prove_an_advantage():
    assert target(lesson(1,"censored"),lesson(2,"short")) is None
    assert target(lesson(1,"censored"),lesson(1,"censored")) is None
    assert target(lesson(2,"missing"),lesson(1,"expired"))==-1
    assert target(lesson(1,"short"),lesson(3,"censored"))==2
    assert target(lesson(0,"slow"),lesson(0,"short"))==0


def test_ambiguous_rows_remain_paired():
    d = json.loads(gzip.decompress(Path("artifacts/cl1865_arc_bounds/results.json.gz").read_bytes()))
    v = d["examples"]
    assert len(v)==88 and len(set(a["seed"] for a in v))==44
    assert sum(x["resolved"] is None and x["original"]!=0 for x in v)==12
    assert sum(x["resolved"] is None for x in v)==32
    assert d["audit"]["complete"]["nonzero"]==4
    assert d["stats"]["original"]["n"]==37
    assert d["stats"]["resolved"]["n"]==39
    assert d["stats"]["eligible"]["n"]==43
    assert d["stats"]["oracle"]["n"]==48
