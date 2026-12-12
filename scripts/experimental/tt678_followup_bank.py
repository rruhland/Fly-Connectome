"""Recover dense public follow-up practice after older physical interventions, excluding TT643."""
from collections import Counter
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt664_setup_credit as credit
from .tt4_transfer_trial import _read,_write,_hash
from .tt258_matched_receives import arrival
from .tt_rally_credit import rally_outcomes

D = credit.D
ROOT = Path("artifacts/tt678_followup_bank")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"records.json.gz"
ART = ROOT.parent
SOURCES = {
    "573":("tt573_new_motor_effects","expanded-protocol.json","practice","expanded/acq-*.json.gz"),
    "582":("tt582_robust_downstream","protocol.json","cases","branch-*.json.gz"),
    "583":("tt583_neighboring_arrivals","protocol.json","families","trial-*.json.gz")
}


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = D.T.check()
    files = [Path(__file__),Path(credit.__file__),D.T.PLAN,D.prior.CAL,
             Path("scripts/experimental/tt503_factored_servo.py"),Path("scripts/experimental/tt258_matched_receives.py"),
             Path("scripts/experimental/tt_rally_credit.py")]
    exclude = set()
    for g in p["games"]:
        src = Path(g["path"])
        files.append(src)
        exclude.add(g["parent"])
        exclude.update(z["card"]["id"] for z in _read(src)["points"])
    sources = {}
    for k,(tag,plan,key,pattern) in SOURCES.items():
        folder = ART/tag
        inputs = sorted(folder.glob(pattern))
        files.extend([folder/plan,*inputs])
        sources[k] = [str(v) for v in inputs]
    _write(PLAN,dict(exclude=sorted(exclude),sources=sources,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Inventory existing native TT478 practice continuations from TT573, TT582, TT583. "
               "Skip all source parents and releases in either TT643 set. Take only physical offers "
               "after the intervention's own receipt. Detect TT503 first public cue, retain 14 earlier "
               "packets and 10 more through the finish decision. Verify every reference update and "
               "absence of intervention on the follow-up. Use public award stream for success and "
               "fault, and deduplicate by TT258 arrival before examining outcomes. Keep the release, "
               "parent, source and actual suffix. Never count siblings as independent starts.",
        gate="Use the bank for new teaching only if >=180 distinct eligible receipts, >=60 with "
             "|vx|>0.5 from >=15 distinct parents and >=25 faults. Separately count outcomes with "
             "observed optical setup, which may be missing at a branch cutoff. Never train a "
             "placement policy by treating absent optics as a loss. This is inventory only."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def onset(x):
    return x is not None and x[4]<-.9 and -1.62<x[1]<-.49 and x[2]>.77


def extract(v,j,c,limits):
    d = v["placements"]["delivered"][j]
    a,h = v["actual_suffix"],v["public_suffix"]
    assert len(a)==len(h)
    first = d["far_contact"]["step"]
    last = d["near_contact"]["step"] if d["near_contact"] else 10**9
    cue = next((t for t,r in enumerate(h) if first<=r["t"]<last and onset(r["x"])),None)
    if cue is None or cue<14 or cue+31>len(h):
        return None
    cut = cue+10
    if not h[cut]["x"] or h[cut]["x"][4]>=-.85 or h[cut]["t"]>=last:
        return None
    obs = h[cue-14:cut+21]
    assert all(r["t"]==obs[0]["t"]+i for i,r in enumerate(obs))
    assert all(r["change"]==0 for r in h[cue:cut+21])
    stride,lo,hi = limits
    ref = np.array([r["ref"] for r in obs])
    controls = np.array(a[cue-14:cut+20])
    np.testing.assert_allclose(ref[1:],np.clip(ref[:-1]+controls*stride,lo,hi),atol=1.e-10,rtol=0)
    measured = credit.setup(h[cut:])
    return dict(onset=h[cue]["t"],history=[{k:r[k] for k in ("x","q","ref")} for r in obs],
                actions=a[cut:cut+21],setup=measured["setup"] if measured else None)


def stats(rows):
    lateral = [v for v in rows if abs(v["history"][24]["x"][3])>.5]
    def count(s):
        paid = [v for v in s if v["case"]["paid"]]
        measured = [v for v in paid if v["setup"] is not None]
        return dict(n=len(s),parents=len({v["case"]["parent"] for v in s}),paid=len(paid),faults=len(s)-len(paid),
                    setup_measured=len(measured),setup_high=sum(v["setup"]>=1. for v in measured))
    return dict(all=count(rows),lateral=count(lateral))


def run():
    p = check()
    start = process_time()
    exclude = set(p["exclude"])
    limits = D.prior.limits()
    rows,seen,audit = [],set(),{}
    for k,(tag,plan,key,_) in SOURCES.items():
        registry = ART/tag/plan
        cases = {r["id"]:r for r in _read(registry)[key]}
        counts = Counter()
        for file in p["sources"][k]:
            v = _read(Path(file))
            c = cases[v["case"] if k=="573" else v["id"]]
            assert v["protocol"]==_hash(registry)
            counts["files"] += 1
            if exclude.intersection((c["id"],c["parent_id"])):
                counts["excluded"] += 1
                continue
            outcomes = rally_outcomes(v["events"])
            for j,o in enumerate(outcomes):
                if j<=c["leg"]:
                    continue
                counts["offered"] += 1
                if o["reward"] is None:
                    counts["unresolved"] += 1
                    continue
                d = v["placements"]["delivered"][j]
                token = arrival(v["events"],d)
                if token in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(token)
                record = extract(v,j,c,limits)
                if record is None:
                    counts["unavailable"] += 1
                    continue
                info = dict(id=c["id"],parent=c["parent_id"],origin=file,leg=j,arrival=token,paid=o["legal"],
                            width=c["width"],source=k)
                rows.append(dict(record,case=info))
                counts["retained"] += 1
        audit[k] = dict(counts)
    _write(BANK,dict(protocol=_hash(PLAN),rows=rows))
    r = stats(rows)
    a,b = r["all"],r["lateral"]
    advance = a["n"]>=180 and b["n"]>=60 and b["parents"]>=15 and a["faults"]>=25
    result = dict(stats=r,audit=audit,cpu=process_time()-start,advance=advance)
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),bank=_hash(BANK)))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()
