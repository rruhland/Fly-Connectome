"""Separate incoming coverage from the effects of earlier arm returns on subsequent risk."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from . import tt660_flight_transfer as L
from .tt4_transfer_trial import _read, _write, _hash

D,T = L.D,L.T
ROOT = Path("artifacts/tt661_return_geometry")
PLAN = ROOT/"protocol.json"
PAIRS = Path("artifacts/tt582_robust_downstream")
MODES = ("stock","side-minus")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = D.T.check()
    L.check()
    files = [Path(__file__),D.T.PLAN,L.PLAN,L.ROOT/"summary.json",*[Path(g["path"]) for g in p["games"]],
             *[Path(g["file"]) for g in _read(T.PLAN)["games"]],*sorted(PAIRS.glob("branch-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="After noting far more |vx|>0.5 on TT553 than TT476 receives, separate serves from later "
               "arrivals. Compare preceding arm landing width, opponent contact width and subsequent optics. "
               "On all TT582 paired interventions choose the legal shot with the more central bounce and "
               "compare the other across four future draws. Compute mean absolute incoming optical sideways "
               "speed near depth -1.15 and actual next return rate, giving each matched draw one vote. "
               "All simulator geometry is retrospective audit only. This cannot qualify a live policy.",
        gate="Prioritize centering only if narrower landing reduces mean absolute incoming lateral speed by "
             ">=0.10 m/s on paired TT582 draws and increases next legal count by >=5, and later stock "
             "arm failure rate on |vx|>0.5 is at least twice as high as the rest on TT568 and TT571 pooled."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def geometry(record,leg,speed,paid):
    d = record["placements"]["delivered"][leg]
    assert d["leg"]==leg
    far = d["far_contact"]
    last = next(e for e in reversed(record["events"]) if e["step"]<=far["step"] and
                e["kind"]=="legal_return" and e["side"]==1)
    return dict(leg=leg,arm=last["location"][0],far=far["location"][0],speed=speed,paid=paid)


def stock(mode):
    prior = None
    for r in D.prior.records(mode):
        c = r["case"]
        if prior!=c["origin"]:
            prior = c["origin"]
            src = _read(Path(prior))
        point = src["points"][c["point"]]
        speed = r["history"][D.T.WINDOW]["x"][3]
        yield geometry(point,c["leg"],speed,c["paid"])


def teacher():
    for g in _read(T.PLAN)["games"]:
        r = _read(Path(g["file"]))["record"]
        for obs,t,j,k,path in D.E.T.examples(g):
            yield geometry(r,j,obs[t]["x"][3],True)


def study(r):
    target = r["target"]
    assert target["legal"]
    j = r["outcomes"][0]["public_index"]
    if not target["powered"] or target["next_legal"] is None:
        return None
    d = r["placements"]["delivered"][j]
    a = d["far_contact"]["step"]
    end = (d["near_contact"] or r["events"][-1])["step"]
    obs = [w for w in r["public_suffix"] if a<w["t"]<end and w["x"] and w["x"][4]<-.85]
    if not obs:
        return None
    x = min(obs,key=lambda w:abs(w["x"][1]+1.15))["x"]
    return geometry(r,j,x[3],target["next_legal"])


def summarize(rows):
    speed = np.abs([v["speed"] for v in rows])
    fast = speed>.5
    paid = np.array([v["paid"] for v in rows],dtype=bool)
    return dict(n=len(rows),faults=int((~paid).sum()),fast=int(fast.sum()),fast_faults=int((~paid&fast).sum()),
                lateral=float(np.mean(speed)),arm=float(np.abs([v["arm"] for v in rows]).mean()),
                far=float(np.abs([v["far"] for v in rows]).mean()))


def evaluate():
    check()
    cohorts = {}
    all_stock = []
    for name,rows in (("teacher",list(teacher())),("practice",list(stock("practice"))),
                      ("transfer",list(stock("transfer")))):
        later = [r for r in rows if r["leg"]>0]
        cohorts[name] = dict(later=summarize(later),opening=summarize([r for r in rows if not r["leg"]]))
        if name!="teacher":
            all_stock.extend(later)
    pooled = summarize(all_stock)
    pairs = []
    for i in range(32):
        for j in range(4):
            a,b = [_read(PAIRS/f"branch-{i:02}-{role}-{j}.json.gz") for role in MODES]
            assert a["target"]["incoming"]==b["target"]["incoming"] and a["seed"]==b["seed"]
            options = [study(r) for r in (a,b)]
            if None in options or options[0]["arm"]==options[1]["arm"]:
                continue
            a,b = sorted(options,key=lambda v:abs(v["arm"]))
            pairs.append(dict(i=i,j=j,narrow=a,wide=b))
    narrow,wide = [summarize([v[k] for v in pairs]) for k in ("narrow","wide")]
    risk_fast = pooled["fast_faults"]/pooled["fast"]
    risk_slow = (pooled["faults"]-pooled["fast_faults"])/(pooled["n"]-pooled["fast"])
    advance = (wide["lateral"]-narrow["lateral"]>=.1 and wide["faults"]-narrow["faults"]>=5
               and risk_fast>=2*risk_slow)
    s = dict(cohorts=cohorts,pooled=pooled,risk_fast=risk_fast,risk_slow=risk_slow,
             narrow=narrow,wide=wide,roots=len({v["i"] for v in pairs}),advance=advance)
    print(s)
    _write(ROOT/"summary.json",dict(s,protocol=_hash(PLAN),pairs=pairs))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","report"])
    design() if ap.parse_args().mode=="design" else evaluate()
