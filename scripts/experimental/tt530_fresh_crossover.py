"""New paired games for the crossover that cleared the complete-game development gate."""
import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import tt530_role_crossover as trial
from .tt4_transfer_trial import _hash, _read, _write

ROOT = trial.ROOT / "fresh"
PLAN = ROOT / "protocol.json"
QUALIFIED = {"opening": trial.Opening, "later": trial.Later}


def check():
    p = _read(PLAN)
    if any(_hash(Path(f)) != value for f, value in p["pins"].items()):
        raise ValueError("Registered controller or assignments changed")
    return p


def seal():
    if PLAN.exists():
        return check()
    ROOT.mkdir(parents=True,exist_ok=True)
    old = _read(trial.ROOT/"results.json")["roles"]
    retained = old["stock"]
    passed = [k for k in QUALIFIED if old[k]["median"] > retained["median"]
              and old[k]["higher"] > old[k]["lower"] and old[k]["zero"] <= retained["zero"]]
    if len(passed) != 1:
        raise ValueError("Require one eligible fixed crossover")
    # Use the original release-fingerprint and held-roster checks. Only the
    # sampled cards are carried over from the allocator into this protocol.
    allocation = trial.source
    with TemporaryDirectory(dir=ROOT.parents[1]) as temp:
        directory = Path(temp)
        with (patch.object(allocation, "ROOT", directory), patch.object(allocation, "PLAN", directory/"protocol.json"),
              patch.object(allocation, "SEED", 5301224)):
            draw = allocation.register()
    p = {k: draw[k] for k in ("assessment","shots","continuation_ids","seed")}
    paths = (Path(__file__), Path(trial.__file__), Path(allocation.__file__), trial.PLAN,
             trial.ROOT/"results.json", trial.COURSE_FILE, Path(trial.COURT.live.__file__),
             Path(trial.COURT.live.separated.__file__))
    p.update(pins={str(f): _hash(f) for f in paths}, selected=passed[0],
             decision="All 24 new games, two fixed arms; prove typical play against stock, retain all paid "
             "openings when not intervening on the first visual approach, measure downstream regressions and zeros. "
             "No exposure label, simulator state or scene ID enters the policy; TT478 physical answers.")
    _write(PLAN,p)
    return p


def play(part, core):
    p = check()
    court = trial.COURT
    court.T.C.worker((core,))
    with (patch.object(court.live,"Shadow",QUALIFIED[p["selected"]]), patch.object(court,"ROOT",ROOT),
          patch.object(court,"PLAN",PLAN)):
        for i in range(part,len(p["assessment"]),2):
            for role in (("stock","shadow") if i%4<2 else ("shadow","stock")):
                court.play_stream(p,i,role)


def grade():
    p = check()
    rows = []
    for i,c in enumerate(p["assessment"]):
        v = dict(index=i,id=c["id"],width=c["exposure"])
        for role in ("stock","shadow"):
            d = _read(ROOT/f"streak-{i:02d}-{role}.json.gz")
            trial.COURT.MATCH.verify_stream(d,p,i)
            if not d["complete"] or d["plan_sha256"]!=_hash(PLAN):
                raise ValueError("Missing registered outcome")
            label = "stock" if role=="stock" else p["selected"]
            v[label] = d["returns"]
        rows.append(v)
    summary = {}
    for label in ("stock",p["selected"]):
        x = [r[label] for r in rows]
        summary[label] = dict(returns=sum(x),median=median(x),best=max(x),zeros=x.count(0),
                              longer=sum(r[label]>r["stock"] for r in rows),shorter=sum(r[label]<r["stock"] for r in rows))
    _write(ROOT/"results.json",dict(protocol=_hash(PLAN),rows=rows,summary=summary))
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("seal","play","grade"))
    ap.add_argument("--part",type=int,choices=(0,1))
    ap.add_argument("--core",type=int)
    args = ap.parse_args()
    if args.stage=="seal": seal()
    elif args.stage=="play": play(args.part,args.core)
    else: grade()
