"""CL1938. Compare experience with constant choices and first-drop calibration."""
from pathlib import Path

import numpy as np

from . import first_material_score as rules, steady_sessions as study
from .steady_sessions import pair, films, sessions

OUT = study.ROOT/"history.json.gz"


def extract(row,files):
    # The CL1916 scorer calls the second response "mixed".
    r = dict(row,mixed=row["broad"])
    for slot,k in zip(rules.report.ROLES,study.NAMES,strict=True):
        p = study.path(r["i"],k,r["panel"])
        files.append(p)
        film, = pair.read(p)
        t,q = rules.cue.cue(film["detections"])
        r[slot] = dict(row[k],read=t,cue=q)
    return r


def phase(i):
    if i%6==5 and any(study.intervention(i-1)):
        return "restore"
    return "changed" if any(study.intervention(i)) else "normal"


def describe(rows,trace):
    out = rules.report.summarize(rows,trace)
    selected = [r[rules.report.ROLES[t["j"]]] for r,t in zip(rows,trace,strict=True)]
    observed = [t["cue"] for t in trace if t["cue"] is not None]
    out.update(observed=len(observed),inactive=sum(s["start"] is None for s in selected),
               by_setup=np.array([t["n"] for t in trace]).reshape(4,6).sum(1))
    for label in ("normal","changed","restore"):
        subset = [(r,t) for r,t in zip(rows,trace,strict=True) if phase(r["i"])==label]
        read = [(r,t) for r,t in subset if t["cue"] is not None]
        err = [t["cue"]-r["level"] for r,t in read]
        out[label] = dict(offers=len(subset),n=sum(t["n"] for r,t in subset),
                          read=len(read),errors=err,
                          wrong=sum((t["cue"]<.58)!=(r["level"]<.58) for r,t in read),
                          action_mismatch=sum(t["j"]!=int(r["level"]<.58) for r,t in subset))
    return out


def main():
    files = [study.RESULT,Path(__file__),Path(study.__file__),Path(rules.__file__),
             Path(rules.report.__file__),Path(rules.cue.__file__),Path(rules.cue.camera.__file__)]
    data = pair.read(study.RESULT)
    assert len(data["proofs"])==100 and len(data["rows"])==48
    paths,report = {},{}
    for law in study.MATERIALS:
        rows = [extract(r,files) for r in data["rows"] if r["panel"]==law]
        assert [r["i"] for r in rows]==list(range(24))
        paths[law] = {k:rules.run(rows,k) for k in rules.NAMES}
        report[law] = {k:describe(rows,t) for k,t in paths[law].items()}
    sessions.base.write(OUT,dict(paths=paths,report=report,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
