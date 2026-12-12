"""Check an exploratory TT634 observation-age effect against independent archives."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from . import tt636_exploration as C, tt536_interleaved_vision as vision
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt637_observation_age")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = _read(C.J.representation.SOURCES)["demos"]
    sources = [Path(__file__),Path(vision.__file__),C.PLAN,C.B.T.ROOT/"summary.json",*map(Path,files)]
    _write(PLAN,dict(files=files,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in sources},
        motivation="In TT634 among descending cues the early teacher with student finish paid 25/25 on capture "
            "ticks and 11/17 between. This subgroup emerged after looking at outcomes. Verify whether observed "
            "shutter phase identifies a material bottleneck elsewhere before acting on the difference.",
        method="Use TT476 teacher strokes on an earlier opponent. Compare availability of a legal choice on the "
            "second teacher decision at +5, counting no such decision as unavailable. Compare to TT636 earned "
            "success by initial phase. Restrict main contrast to negative camera vertical velocity. Include "
            "rising ball results for context. Bootstrap by release, keeping four correlated TT636 runs together. "
            "Do not interpret as changing camera frequency or a matched intervention.",
        gate="Consider testing phase aware preparation only for a capture advantage >=0.08 in +5 availability "
             "and >=0.05 in pooled actual direct success, with same sign in at least three of four policies."))


def teacher(paths):
    rows = []
    for i,f in enumerate(paths):
        r = _read(Path(f))["record"]
        for v in r["placements"]["delivered"]:
            if not v["far_contact"] or not v["near_bounce"]:
                continue
            t0 = v["far_contact"]["step"]
            t1 = v["near_contact"]["step"] if v["near_contact"] else len(r["actions"])
            searches = [s for s in r["searches"] if t0<=s["tick"]<t1]
            if not searches:
                continue
            t = searches[0]["tick"]
            x = r["public_demonstration"][t]["x"]
            second = next((s["legal_trials"] for s in searches if s["tick"]==t+5),None)
            rows.append(dict(group=i,odd=t%2,down=x[5]<0,score=bool(second),first=bool(searches[0]["legal_trials"]),
                             legal=bool(v["near_landed"]),missing=second is None))
    return rows


def direct():
    p = _read(C.ROOT/"summary.json")
    rows = []
    with C.context():
        for role in C.ROLES:
            for i,sha in enumerate(p["results"][role]["files"]):
                f = C.T.path(role,i)
                assert _hash(f)==sha
                for pt in _read(f)["points"]:
                    windows = {w["t"]:w for w in pt["windows"]}
                    for credit in pt["credit"]:
                        w = windows[credit["onset"]]
                        rows.append(dict(group=i,role=role,odd=w["t"]%2,down=w["k"][5]<0,score=credit["legal"]))
    return rows


def compare(rows,field="score"):
    cells = {}
    counts = []
    for i in sorted({r["group"] for r in rows}):
        group = [r for r in rows if r["group"]==i and r["down"]]
        counts.append([[sum(r[field] for r in group if r["odd"]==j),sum(r["odd"]==j for r in group)] for j in (0,1)])
    for down in (True,False):
        for j in (0,1):
            cell = [r[field] for r in rows if r["down"]==down and r["odd"]==j]
            cells[("fall" if down else "rise")+str(j)] = [sum(cell),len(cell)]
    n = len(counts)
    def difference(a):
        return a[...,0,0]/a[...,0,1]-a[...,1,0]/a[...,1,1]
    indices = np.random.default_rng(637).integers(n,size=(5000,n))
    draws = np.asarray(counts)[indices].sum(axis=1)
    valid = (draws[:,:,1]>0).all(axis=1)
    return dict(cells=cells,diff=float(difference(np.sum(counts,axis=0))),
                interval=np.quantile(difference(draws[valid]),[.025,.975]).tolist(),valid=int(sum(valid)))


def report():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p["pins"].items())
    a = teacher(p["files"])
    t = {name:compare(a,name) for name in ("first","score","legal")}
    print(t,len(a),sum(r["missing"] for r in a),flush=True)
    b = direct()
    d = {name:compare([v for v in b if v["role"]==name]) for name in C.ROLES}
    pooled = compare(b)
    advance = t["score"]["diff"]>=.08 and pooled["diff"]>=.05 and sum(v["diff"]>0 for v in d.values())>=3
    print(d,pooled,advance,flush=True)
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),source=_hash(C.ROOT/"summary.json"),teacher=t,
        missing_second=sum(r["missing"] for r in a),direct=d,pooled=pooled,advance=advance))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","report"])
    design() if ap.parse_args().mode=="design" else report()
