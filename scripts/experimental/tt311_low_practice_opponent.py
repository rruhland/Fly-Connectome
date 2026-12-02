"""Commission low-right practice deliveries by their actual deep flight at the fixed clamp."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt273_cell_commission as native
from . import tt301_rotated_releases as pool, tt307_carried_transfer as previous
from .tt19_view_full_game import digest_json
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt311_low_practice_opponent")
PLAN = ROOT/"protocol.json"
SEED, N = 311021226, 24
ORDINARY = native.op.portfolio
# Enclose the measured paid right contacts without assigning a contact to the learner.
LOW = [.30, -1.52, .945, 3.10]
HIGH = [.40, -1.44, .995, 3.75]


def menu(c, leg, fallback=True):
    options = ORDINARY(c, leg, fallback)
    if leg:
        return options
    rng = np.random.default_rng([c["seed"], SEED])
    requested = [dict(sector="right", stratum="low_right_practice", target=rng.uniform(LOW,HIGH).tolist())
                 for _ in range(3)]
    return [dict(v,rank=j) for j,v in enumerate(requested + options[3:])]


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p["inputs"].items()):
            raise ValueError("Changed source of sealed course")
        return p
    p301=pool.seal(); p307=previous.seal()
    records=pool.measured_launches(pool.reference.FEEDS)
    _,_,used,denied,bounds,_=pool.reference.candidate_pool()
    for c in pool.reference.checked()["assessment"] + p301["cards"] + p307["practice"] + p307["assessment"]:
        denied.add(c["id"]);used.update([c["seed"],c["reply_seed"]])
    eligible=[i for i in pool.eligible(records,denied,bounds) if i%2]
    rng=np.random.default_rng(SEED)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in used:
            continue
        used.add(s);return s
    ids=rng.choice(eligible,N,replace=False)
    cards=[dict(card(int(i),"full",j,seed()),opening="random",profile="reach",reply_seed=seed()) for j,i in enumerate(ids)]
    p=dict(seed=SEED, ready=p307["ready"], cards=cards, shots={str(i):pool.rotate(records[i]) for i in ids},
           inputs={str(f):_hash(f) for f in (pool.PLAN, previous.PLAN, pool.reference.FEEDS,Path(native.op.__file__))},
           target_bounds=[LOW,HIGH], arms=["ordinary","practice"], depth=[-1.40,-1.55],x=[.24,.45],z_max_exclusive=1.,
           purpose="Stationary physical exposure comparison, one pair per fresh recorded release. "
                   "Three independent opening proposals target a previously observed low-right paid region under "
                   "the old right-wing physical gate. Ordinary fallback, subsequent random shots, joint and table "
                   "physics unchanged. Require actual incoming through the full specified depth slab below 1 m, "
                   "within the right band. Earlier stationary touch censors missing path; preserve all far faults.")
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);return p


def through(path, p):
    a=np.asarray(path)
    if a.ndim!=2 or len(a)<2:
        return None
    # Only consider consecutive native pre-touch points on one continuous inbound flight.
    values=[]
    for depth in p["depth"]:
        cross=np.flatnonzero((a[:-1,2]>=depth)&(a[1:,2]<depth)&(np.diff(a[:,0])<.008))
        if len(cross)!=1:
            return None
        j=int(cross[0]);alpha=(depth-a[j,2])/(a[j+1,2]-a[j,2])
        values.append(a[j]+alpha*(a[j+1]-a[j]))
    lo,hi=values
    segment=np.vstack([lo,a[(a[:,0]>lo[0])&(a[:,0]<hi[0])],hi])
    if lo[0]>=hi[0] or np.any(np.diff(segment[:,0])>.008) or np.any(np.diff(segment[:,2])>1e-8):
        return None
    x,z=segment[:,1],segment[:,3]
    return dict(x=[float(x.min()),float(x.max())],z=[float(z.min()),float(z.max())],
                low=bool(z.max()<p["z_max_exclusive"]),
                right=bool(x.min()>=p["x"][0] and x.max()<=p["x"][1]),vz=lo[6],samples=len(segment))


def run(role):
    p=seal();dst=ROOT/(role+".json.gz")
    rows=_read(dst)["rows"] if dst.exists() else []
    with (patch.object(native.op,"portfolio",menu if role=="practice" else ORDINARY),
          native.centered(p["ready"]), closing(native.op.arena()) as a):
        for c in p["cards"][len(rows):]:
            rows.append(native.play(a,c,p["shots"][str(c["id"])]))
            _write(dst,dict(plan_sha256=_hash(PLAN),role=role,rows=rows))


def report():
    p=seal();result={}
    for role in p["arms"]:
        d=_read(ROOT/(role+".json.gz"))
        if d["plan_sha256"]!=_hash(PLAN):
            raise ValueError("Wrong assignment")
        rows=[]; counts=Counter()
        for c,r in zip(p["cards"],d["rows"],strict=True):
            if c!=r["card"] or r["shot"]!=p["shots"][str(c["id"])]:
                raise ValueError("Wrong actual release")
            q=r["observations"][0];actual=q["legal_delivery"]
            feed=any(e["kind"]=="legal_return" and e["side"]==1 for e in r["events"])
            counts["assigned"]+=1;counts["delivered"]+=actual
            counts["no_feed"]+=not feed;counts["far_failure"]+=feed and not actual
            proof=None;ds=None
            if actual:
                place=r["placements"]["delivered"][0];sel=q["selected"];path=q["path"]
                proof=(native.op.atlas().screen(path,sel["cell"]) if "cell" in sel else native.op.old.atlas().screen(path,sel["sector"]))
                if proof is None and place["near_contact"] is None:
                    raise ValueError("Legal offer lacks physical reach proof")
                ds=through(path,p)
                counts["full_path"]+=ds is not None
                if ds:
                    counts["low"]+=ds["low"];counts["right"]+=ds["right"];counts["qualifying"]+=ds["right"] and ds["low"]
            rows.append(dict(id=c["id"],feed=feed,delivered=actual,reach="timed_patch" if proof else "touch" if actual else None,
                             selected=q["selected"],deep_interval=ds,terminal=r["reason"]))
        result[role]=dict(counts=counts,rows=rows,cpu_s=sum(r["cpu_s"] for r in d["rows"]))
    _write(ROOT/"results.json",result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","ordinary","practice","report"))
    k=parser.parse_args().stage
    if k=="seal":seal()
    elif k=="report":report()
    else:run(k)
