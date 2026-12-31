"""Read-only optical separation screen on CL2115 and earlier CL2111 records."""
import gzip
import hashlib
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import grip_cycle115_marks as observer

ROOT=Path("artifacts/cl2115_grip_cycle")
EARLIER=Path("artifacts/cl2111_reversal")
PLAN=ROOT/"MARKS.md"
OUT=ROOT/"marks.json"


def observations(paths):
    for path in paths:
        with gzip.open(path) as f:
            for r in json.load(f)["groups"]["carry"]:
                yield r["log"]


def counts(history,label):
    calls=[row["choice"] for row in history]
    return dict(n=len(history),correct=calls.count(label),wrong=len(history)-calls.count(
        label)-calls.count(None),nearest=sum(row["nearest"]==label for row in history))


def compare(paths,label,noise):
    rng=np.random.default_rng(211503) if noise else None
    records=[observer.read(log,rng) for log in observations(paths)]
    assert len(records)%8==0
    out={}
    for scope,names in (("binary",("desk","high")),("all",observer.NAMES)):
        one=[observer.decide([x],names) for x in records]
        history=[observer.decide(records[k:k+8],names) for k in range(0,len(records),8)]
        out[scope]=dict(each=counts(one,label),first=counts(one[::8],label),
                        history=counts(history,label),offers=one,groups=history)
    return out


def main():
    t=process_time()
    files={Path(__file__),Path(observer.__file__),PLAN}
    sets={"desk":[ROOT/"loaded-000.json.gz"],"high":[ROOT/"loaded-001.json.gz"],
          "rendered":[EARLIER/f"mjpg-{i}.json.gz" for i in (0,2,4,6)]}
    results={}
    for key,paths in sets.items():
        files.update(paths)
        label="high" if key=="high" else "desk"
        results[key]=[compare(paths,label,noise) for noise in (False,True)]
        print(key,[(s["binary"]["each"],s["all"]["each"]) for s in results[key]])
    pins={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    with OUT.open("x") as f:
        json.dump(dict(results=results,pins=pins,cpu=process_time()-t),f,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
