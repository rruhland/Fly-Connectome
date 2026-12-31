"""CL2028. Pre-play amendment when the previously unused recording pool ran out."""
import json
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

from . import rival_fresh as study, fresh_revision as fresh
from .rival_fresh import ROOT,LOCK,PLAN,DECK,RESERVE,SEED,job

NOTE=ROOT/"EXPANSION.md"
PREPARE=ROOT/"expansion-lock.json"
RANGES=ROOT/"ranges.json"
SPAN=.05


def broader(limits):
    old=np.asarray(limits,float)
    if old.shape!=(2,6) or not np.all(old[0]<old[1]):
        raise ValueError("unrecognized release envelope")
    delta=SPAN*(old[1]-old[0])
    return old+np.stack((-delta,delta))


def describe(deck,raw,pool,old):
    rows=[]
    lo,hi=broader(old)
    for key,sig in deck["fingerprints"].items():
        from scripts.experimental.tt19_view_full_game import digest_json
        m=pool.rotate(raw[int(key)])
        assert digest_json({k:v for k,v in m.items() if k!="id"})==sig
        values=np.array(pool.vector(m)[:6])
        assert ((lo<values)&(values<hi)).all()
        if key in deck["shots"]:
            assert m==deck["shots"][key]
        outside=(values<=old[0])|(values>=old[1])
        rows.append(dict(id=int(key),assessment=key in deck["shots"],
                         outside=[k for k,v in zip(pool.AXES[:6],outside) if v]))
    return rows


def generate():
    from scripts.experimental import tt562_rehearsal_course as allocator
    assert not DECK.exists() and not (ROOT/"sources.json.gz").exists()
    assert job.pins(map(Path,json.loads(LOCK.read_bytes())))==json.loads(LOCK.read_bytes())
    pool,raw=allocator.S.match.measured()
    files=[LOCK,PLAN,NOTE,Path(__file__),Path(study.__file__),Path(allocator.__file__),
           Path(pool.__file__),Path(pool.reference.__file__),Path(fresh.__file__)]
    stamp=job.pins(files)
    if PREPARE.exists():
        assert stamp==json.loads(PREPARE.read_bytes())
    else:
        with PREPARE.open("x") as f:
            json.dump(stamp,f,indent=2)
            f.write("\n")
    eligible=pool.eligible
    enrollment=[]
    def enroll(records,deny,bounds):
        old=eligible(records,deny,bounds)
        new=eligible(records,deny,broader(bounds))
        assert len(old)==19 and set(old).issubset(new)
        enrollment.append((len(old),len(new),bounds.copy()))
        return new
    with (patch.object(pool,"eligible",enroll),
          patch.multiple(fresh,ROOT=ROOT,RESERVE=RESERVE,ALLOCATION=DECK,SEED=SEED)):
        fresh.allocate()
    (prior,n,bounds),=enrollment
    bundle=json.loads(DECK.read_bytes())
    study.check(bundle["deck"])
    rows=describe(bundle["deck"],raw,pool,bounds)
    report=dict(old=prior,current=n,limits=bounds.tolist(),extended=broader(bounds).tolist(),
                measured=rows,pins=job.pins([*files,PREPARE,DECK]))
    with RANGES.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(prior,n,sum(bool(r["outside"]) for r in rows if r["assessment"]))


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    generate()
