"""Grow a direct policy using full-point reward while retaining previously earned returns."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import tt452_dyna_course as motor
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt456_retained_returns")
MODEL = ROOT / "movement-memory.json"
PLAN = ROOT / "new-starts.json"
SEED = 4561203


def native_point(events):
    """Find a scored endpoint, allowing the solver's same-time separation tail."""
    end = next((i for i,e in enumerate(events) if e["kind"] in ("point","let","timeout")),None)
    if end is None or events[end]["kind"]!="point":
        return None
    terminal = events[end]
    # TT29's physical auditor uses the same timestamp boundary. Preserve
    # those diagnostic events in all hashes and tapes, but never let later
    # scores or a second point silently leak into a one-point grade.
    if any(e["kind"]!="separation" or abs(e["time"]-terminal["time"])>=1e-9
           for e in events[end+1:]):
        raise ValueError("Unexpected native events after a scored point")
    return terminal


def grade(row):
    receipts = rally_outcomes(row["events"])
    delivered = row["placements"]["delivered"]
    if len(receipts) != len(delivered) or native_point(row["events"]) is None:
        raise ValueError("Complete native point and public score disagree")
    for result, physical in zip(receipts,delivered,strict=True):
        if result["legal"] != bool(physical["near_landed"]):
            raise ValueError("Public landing and physical return disagree")
    return dict(own=int(sum(a["reward"] for a in receipts)), offers=len(receipts),
                opening=receipts[0]["reward"] if receipts else None,
                won_on_return=any(a["won_on_return"] for a in receipts),
                powered=sum(a["powered"] for a in receipts))


def first_key(row, home):
    previous = None
    for _, x, q, ref, _ in row["public"]:
        q = np.asarray(q)
        if previous is not None and x is not None and motor.RANGE[0]<x[1]<motor.RANGE[1] and x[4]<-1.1:
            return motor.key(np.asarray(x),q[:5],np.asarray(ref[:5]),q[:5]-previous[:5],home)
        previous = q
    return None


def lost_legal(before, after):
    def keyed(r):
        return {arrival(r["events"], d): s["legal"] for d,s in
                zip(r["placements"]["delivered"],rally_outcomes(r["events"]),strict=True)}
    a,b = keyed(before),keyed(after)
    return any(a[k] and not b[k] for k in a.keys() & b.keys())


def example(pair, option, home):
    old,new = pair["base"],pair["learned"]
    key = first_key(old,home)
    if key is None:
        if old["actions"] != new["actions"]:
            raise ValueError("Intervention preceded the public routing cue")
        return None
    if not np.array_equal(key,first_key(new,home)):
        raise ValueError("Routes did not start from the same public observation")
    a,b = grade(old),grade(new)
    lost = (lost_legal(old,new) or (a["won_on_return"] and not b["won_on_return"])
            or (a["opening"]==1 and b["opening"]!=1) or b["own"]<a["own"])
    learned = not lost and (b["own"]>a["own"] or b["won_on_return"] and not a["won_on_return"])
    return dict(id=pair["id"],key=key.tolist(), option=option if learned else 0,
                before=a, after=b, lost=lost, source=option)


class RetainedField:
    """Choose an earned direct readout once from the common first approach."""
    def __init__(self, data):
        self.fields = (motor.Field(),motor.Field(_read(motor.ACTUAL)["actual_learning"]))
        self.home = self.fields[0].home
        self.keys = np.array([s["key"] for s in data])
        self.labels = np.array([s["option"] for s in data])
        self.option = None
        self.observed = None

    def predict(self, key):
        if self.option is None:
            self.observed = key.copy()
            self.option = self.select(key)
        if self.option:
            return self.fields[self.option-1].predict(key)
        return np.zeros(5)

    def select(self,key):
        # Current optics and body both have to resemble the recorded improvement.
        # Earlier paid games and physically worse choices bound its region of use.
        delta = self.keys-key
        distance = np.sqrt(np.mean(delta[:,:6]**2,axis=1)+.55*np.mean(delta[:,6:]**2,axis=1))
        best = int(np.argmin(distance))
        label = int(self.labels[best])
        if label == 0:
            return 0
        competing = distance[self.labels != label]
        radius = min(.88, np.min(competing)*.82) if len(competing) else .88
        return label if distance[best] <= radius else 0


def read_practice():
    rows=[]
    for scope,j in (("practice",1),("held",2)):
        rows.extend((pair,j) for pair in _read(motor.ROOT/f"{scope}-physical.json.gz")["rows"])
    return rows


def fit():
    ROOT.mkdir(exist_ok=True)
    home = motor.Field().home
    data=[case for pair,j in read_practice() if (case:=example(pair,j,home)) is not None]
    aliases = {}
    for z in data:
        key = tuple(z["key"])
        if key in aliases and aliases[key] != z["option"]:
            raise ValueError("Contradictory stored movement at identical cue")
        aliases[key]=z["option"]
    guard=RetainedField(data)
    assert all(guard.select(np.asarray(z["key"]))==z["option"] for z in data)
    _write(MODEL,dict(rows=data,source=[_hash(motor.ROOT/f"{s}-physical.json.gz") for s in ("practice","held")]))
    print("Learned and protected",len(data),sum(bool(z["option"]) for z in data),flush=True)


def seal(path=PLAN, model=MODEL, seed_value=SEED, residue=4, before=456):
    if path.exists():
        p=_read(path)
        if p["model"]!=_hash(model):raise ValueError("Changed acquired memory")
        return p
    g=motor.G
    pool=motor.C.mixed.h.old.base.low.pool;raw=pool.measured_launches(g.FEEDS)
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    paths=set(g.manifests(before=before))
    for folder in ROOT.parent.glob("tt4[345][0-9]_*"):
        paths.update(folder.glob("*plan.json"));paths.update(folder.glob("**/protocol.json"))
    for manifest in paths:
        for v in g.fresh.records(_read(manifest)):
            i=v.get("id",v.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(v[k] for k in ("seed","reply_seed") if isinstance(v.get(k),int))
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen={fp(i) for i in deny if i in raw}; ids=[]
    for i in sorted(pool.eligible(raw,deny,limits)):
        if i%16==residue and fp(i) not in seen:
            ids.append(i);seen.add(fp(i))
    rng=np.random.default_rng(seed_value);rng.shuffle(ids)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    cards=[]
    for mode in ("compact","lateral"):
        part=ids[:64];del ids[:64]
        sample=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",exposure=mode,reply_seed=seed())
                for j,i in enumerate(part)]
        sample.sort(key=lambda c:motor.draw(c,0)[0])
        cards.extend(sample[int(i)] for group in np.array_split(np.arange(len(sample)),4)
                     for i in rng.choice(group,3,replace=False))
    rng.shuffle(cards);cards=[dict(c,index=j) for j,c in enumerate(cards)]
    p=dict(model=_hash(model),assessment=cards,shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards},
           objective="Score one for any legal arm landing, including a winning return. Keep absent feeds separate. "
                     "Protect prior true return, won points, openings and lengths. Evaluate median and playable "
                     "zeros on both 12-start families, all independently reactive full points.")
    _write(path,p);return p


def compact(row):
    return dict(grade=grade(row),actions=digest_json(row["actions"]),events=digest_json(row["events"]),
                placements=digest_json(row["placements"]))


def run_one(job):
    card,shot=job
    guard=RetainedField(_read(MODEL)["rows"])
    world=motor.WORLD[0]
    before=motor.play(world,card,shot,"entry",guard)
    after=motor.play(world,card,shot,"proposal",guard)
    return dict(id=card["id"],width=card["exposure"], selected=guard.option,before=compact(before),
                after=compact(after), lost_exact=lost_legal(before,after),
                before_tape=before["actions"],after_tape=after["actions"],
                before_events=before["events"],after_events=after["events"])


def run(cores):
    plan=seal();path=ROOT/"new-games.json.gz"
    out=_read(path) if path.exists() else dict(model=_hash(MODEL),plan=_hash(PLAN),rows=[])
    if out["plan"]!=_hash(PLAN) or out["model"]!=_hash(MODEL):raise ValueError("Changed course on resume")
    done={z["id"]:z for z in out["rows"]}
    cards=plan["assessment"]
    jobs=[(c,plan["shots"][str(c["id"])]) for c in cards if c["id"] not in done]
    if not jobs:return
    with get_context("spawn").Pool(len(cores),initializer=motor.worker,initargs=(cores,)) as pool:
        for row in pool.imap_unordered(run_one,jobs,chunksize=1):
            done[row["id"]]=row;out["rows"]=[done[c["id"]] for c in cards if c["id"] in done];_write(path,out)
            print(len(done),row["id"],row["selected"],row["before"]["grade"]["own"],row["after"]["grade"]["own"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("step",choices=("fit","run"));parser.add_argument("--cores",type=int,nargs="+",default=[1,3])
    args=parser.parse_args()
    if args.step=="fit":fit();seal()
    else:run(args.cores)
