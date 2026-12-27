"""Repackage public detections as numeric records for the isolated reader."""
import argparse
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import desk_sideways_ready as reader, desk_sideways_score as study

ROOT = study.ROOT
PROTOCOL = ROOT/"KIT_PROTOCOL.md"
LOCK = "4164081b7f9153c16c4ea6c8e8441101625c6e351c42ba4d66fcc4d84d6336d6"
SCRIPT = Path(reader.__file__)
GIT = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91"
PACKAGE = ROOT/"desk-sideways.zip"


def convert(row):
    active = next((t["obs"]["now"] for t in row["trace"] if t["started"]), None)
    if active is None:
        return None
    detections = row["detections"]
    held = [m["face"] for m in detections if m["face"] and m["gate"]["read"] < 0][:5]
    survey = list(map(median, zip(*held)))
    data = dict(version=3, active=100.+active, survey=dict(blade=survey), summary=dict(demo=False),
                samples=[], marks=[])
    for m in detections:
        stamp, read = m["gate"]["stamp"], m["gate"]["read"]
        data["samples"].append(dict(stamp=stamp+100., sampled=read+100.))
        data["marks"].append([m["face"] and m["face"][:2], m["ball"], None])
    return data


def changed(record, mode):
    data = deepcopy(record)
    if mode == "missing":
        for s,m in zip(data["samples"],data["marks"],strict=True):
            if s["sampled"]>data["active"]:
                m[1] = None
    if mode in ("left","right"):
        x,y,_ = data["survey"]["blade"]
        a = radians(-8 if mode=="left" else 8)
        for row in data["marks"]:
            for p in row[:2]:
                if p:
                    u,v = p[0]-x,p[1]-y
                    p[0],p[1] = x+u*cos(a)-v*sin(a), y+u*sin(a)+v*cos(a)
    return data


def check(record):
    frames,survey,_ = reader.read(record)
    radius = reader.held(frames,survey)
    if radius is None:
        return
    points = reader.coordinates(frames,radius)
    series = study.input_data.model.Series([
        study.model.eyes.Frame(j,p.stamp,p.read,p.g,True,False) for j,p in enumerate(points)],
        [p.x for p in points])
    predictions = study.model.observe(series)
    report = reader.inspect(record)
    for stage,c in report["forecast"].items():
        q = predictions.get(stage)
        assert bool(c) == bool(q)
        if q:
            assert c["read_ms"] == q.read and abs(c["offset"]-q.x-q.u) < 1e-8
            assert abs(c["wide"]-q.radius((1.,1.))) < 1e-8


def grade(rows):
    valid = [r["report"] for r in rows if r["report"]]
    out = reader.summary(valid)
    for stage, summary in out["stages"].items():
        pairs = [(r["report"]["forecast"][stage],r["actual"]) for r in rows if r["report"]
                 and r["report"]["forecast"][stage] and r["actual"] and r["actual"]["stamp"] is not None]
        early = [(c,t) for c,t in pairs if t["stamp"]-c["read_ms"]>=100.]
        with_label = [(c,t) for c,t in pairs if c.get("lead_ms") and c["lead_ms"][1] >= 100.]
        summary.update(physical=len(pairs), physical_early=len(early),
                       correct=sum(c["offset"]*t["y"]>0 for c,t in early),
                       claimed=len(with_label),
                       late=sum(t["stamp"]-c["read_ms"]<100. for c,t in with_label))
    return out


def kit(examples):
    files = {SCRIPT.name:SCRIPT.read_bytes(),"START.md":(ROOT/"START.md").read_bytes()}
    files.update({name+".json":json.dumps(data,allow_nan=False).encode() for name,data in examples.items()})
    with TemporaryDirectory() as temp:
        path = Path(temp)/PACKAGE.name
        with ZipFile(path,"x") as out:
            for name, blob in files.items():
                out.writestr(ZipInfo(name),blob,compress_type=ZIP_DEFLATED)
        with ZipFile(path) as archive:
            archive.extractall(temp)
        for name,data in examples.items():
            args = [sys.executable,"-I","-B",SCRIPT.name,name+".json"]
            result = json.loads(subprocess.check_output(args+["--json"],cwd=temp))
            assert result["drops"] == [reader.inspect(data)]
            subprocess.check_output(args,cwd=temp)
        return path.read_bytes()


def compute():
    assert sha256(PROTOCOL.read_bytes()).hexdigest()==LOCK
    primary = ROOT/"results.json.gz"
    files = [PROTOCOL, Path(__file__), SCRIPT, primary, ROOT/"START.md"]
    raw = json.loads(gzip.decompress(primary.read_bytes()))
    grades = raw["rows"]["simulation"]
    rows, examples = [], {}
    for (_,film,r), entry in zip(study.study.streams(files),grades,strict=True):
        assert film["seed"]==entry["key"]
        record = convert(r)
        if record is None:
            continue
        check(record)
        for mode in ("original","left","right","missing"):
            data = changed(record,mode)
            report = reader.inspect(data)
            rows.append(dict(seed=entry["key"],mode=mode,report=report,actual=entry["actual"]))
            if mode=="original" and report["target"] and report["forecast"]["rise"]:
                examples.setdefault("simulated",data)
    examples["missing"] = changed(examples["simulated"],"missing")
    stats = {k:grade([r for r in rows if r["mode"]==k]) for k in ("original","left","right","missing")}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    for name in ("practice","desk","attempt","ready"):
        key = f"{GIT}:scripts/bouncing/{name}.py"
        pins[key] = sha256(subprocess.check_output(["git","show",key])).hexdigest()
    package = kit(examples)
    return dict(pins=pins,offers=len(grades),activated=len(rows)//4,stats=stats,
                package=sha256(package).hexdigest(),rows=rows), package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    options = parser.parse_args()
    data, package = compute()
    results = ROOT/"kit.json.gz"
    if options.record:
        payload = json.dumps(dict(data,cpu=study.cpu()),allow_nan=False).encode()
        with results.open("xb") as out:
            out.write(gzip.compress(payload,mtime=0))
        with PACKAGE.open("xb") as out:
            out.write(package)
    else:
        expected = json.loads(gzip.decompress(results.read_bytes()))
        expected.pop("cpu")
        assert expected == data and PACKAGE.read_bytes()==package
    print(data["stats"]["original"])
    print("CPU", study.cpu())


if __name__ == "__main__":
    main()
