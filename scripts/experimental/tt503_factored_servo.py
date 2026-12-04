"""Preserve the teacher's inexpensive learned joint controllers and distill its remaining choices."""
from argparse import ArgumentParser
from collections import deque
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt43_temporal_servo as early
from . import tt487_teacher_residual as base
from . import tt489_direct_streaks as incumbent
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt503_factored_servo")
PLAN = ROOT/"protocol.json"
WEIGHTS = ROOT/"targets.npz"
SEED = 5031204


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p["pins"].items()):
            raise ValueError("Changed registered inputs")
        return p
    original = base.seal()
    pool,raw = incumbent.match.measured()
    _,_,seeds,used,limits,_ = pool.reference.candidate_pool()
    g = base.source.G
    manifests = set(g.manifests(before=503))
    for folder in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if folder==ROOT:
            continue
        for glob in ("*plan.json","**/protocol.json","*allocation.json","*starts.json","**/streak-*.json.gz","fresh-??-initial.json.gz"):
            manifests.update(folder.glob(glob))
    for f in manifests:
        for r in g.fresh.records(_read(f)):
            i = r.get("id",r.get("release"))
            if isinstance(i,int):
                used.add(i)
            seeds.update(r[j] for j in ("seed","reply_seed") if isinstance(r.get(j),int))
    def fp(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen = {fp(i) for i in used if i in raw}
    eligible = sorted(i for i in pool.eligible(raw,used,limits) if i%16==3)
    rng = np.random.default_rng(SEED)
    rng.shuffle(eligible)
    ids = []
    for i in eligible:
        sig=fp(i)
        if sig not in seen:
            seen.add(sig)
            ids.append(i)
        if len(ids)==80:
            break
    if len(ids)<40:
        raise ValueError("Insufficient untouched starts")
    def draw():
        while (v:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(v)
        return v
    cards = [dict(pool.card(i,"full",j,draw()),index=j,opening="random",profile="reach",
                  exposure=("compact","lateral")[j%2],reply_seed=draw()) for j,i in enumerate(ids[:24])]
    model = early.ROOT/"prior.npz"
    pins = [Path(__file__),base.PLAN,base.ROOT/"residual.npz",model,model.with_suffix(".json"),
            Path(early.__file__),Path(base.local.partner.__file__),Path("artifacts/tt478_short_footwork/qualification-results.json")]
    p=dict(seed=SEED,assessment=cards,shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards},
           continuation_ids=ids[24:],demos=original["demos"],pins={str(f):_hash(f) for f in pins},
           method="Reuse the published 7-sample optical/encoder motor readout at its exact original gain. "
           "Distill only changes to this plus the original raw controller. Infer possible update age from the "
           "teacher's public optical eligibility and its five-clock update cadence. No teacher, simulated "
           "candidate, future observation, issued command list or plan ID at inference. Compare age-conditioned "
           "direct actor to incumbent on all 24 prospective full carried streaks, pooled-age ablation on first 8. "
           "Verify all teacher changes outside potential new choices are exactly reproduced by the cheap base.")
    _write(PLAN,p)
    return p


@lru_cache(maxsize=1)
def prior():
    return early.reload(early.ROOT/"prior.npz")


class CheapControls:
    def __init__(self):
        self.samples = deque(maxlen=7)
        self.age = -1
        self.tick = 0
        self.next = 0

    def observe(self,x,q,raw):
        if self.age>=0:
            self.age = self.age+1 if self.age<4 else -1
        possible = x is not None and x[4]<-.9 and -1.62<x[1]<-.49 and x[2]>.77
        if x is not None and x[4]>.9:
            self.age = -1
        if possible and self.tick>=self.next:
            self.age = 0
            self.next = self.tick+5
        self.tick += 1
        target=raw.copy()
        active=False
        if x is None or x[4]>=-.9:
            self.samples.clear()
        else:
            self.samples.append(np.r_[x,q[:5]])
            if len(self.samples)==7 and -.57<x[1]<1.35:
                inferred=q[:5]+prior().predict(early.feature(self.samples))[0]
                target[:5] += .65*np.clip(inferred-raw[:5],-.25,.25)
                active=True
        return target,self.age,active


def fit():
    p = seal()
    targets,ages = [],[]
    total_active=0
    independent_clocks=0
    phase_counts=np.zeros(5,dtype=int)
    max_error=0.
    for filename in p["demos"]:
        tape = _read(Path(filename))["record"]
        sensor=CheapControls()
        starts=[]
        for z in tape["public_demonstration"]:
            x = None if z["x"] is None else np.asarray(z["x"])
            raw=np.asarray(z["base_ref"])
            reference,age,active=sensor.observe(x,np.asarray(z["q"]),raw)
            delta=np.array(z["teacher_ref"])[:5]-reference[:5]
            targets.append(delta)
            ages.append(age)
            total_active+=active
            if age==-1:
                independent_clocks+=1
                max_error=max(max_error,float(np.max(abs(delta))))
            else:
                phase_counts[age]+=1
                if age==0:
                    starts.append(z["t"])
        if starts != [note["tick"] for note in tape["searches"]]:
            raise ValueError(f"Public opportunity times do not reconstruct the known training schedule for {filename}")
    if max_error>1.e-10 or total_active!=16977:
        raise ValueError(f"Known cheap teacher reconstruction failed: {max_error}, {total_active}")
    np.savez_compressed(WEIGHTS,targets=np.asarray(targets,np.float32),ages=np.asarray(ages,np.int8))
    _write(ROOT/"decomposition.json",dict(clocks=len(ages),independent_clocks=independent_clocks,
          temporal=total_active,per_age=phase_counts.tolist(),max_nonopportunity_target_error=max_error,weights=_hash(WEIGHTS)))


@lru_cache(maxsize=2)
def banks(role):
    with np.load(WEIGHTS) as z:
        ages=z["ages"]
        targets=z["targets"].astype(float)
    _,keys,_=base.bank()
    if len(keys)!=len(ages):
        raise ValueError("Misaligned training bank")
    heads={}
    for age in (range(5) if role=="phased" else [-1]):
        mask=(ages==age) if role=="phased" else ages>=0
        k=keys[mask]
        heads[age]=cKDTree(k),k,targets[mask]
    return heads


class Player(base.Player):
    def __init__(self,role):
        super().__init__("raw")
        self.role=role
        self.prior=CheapControls()
        self.heads=banks(role)

    def command(self,x,q,ref,stride,lo,hi):
        at=process_time()
        raw=self.observed.base(x,q)
        key=self.observed.key(x,q,ref,raw)
        target,age,_=self.prior.observe(x,q,raw)
        if age>=0:
            self.tree,self.keys,self.targets=self.heads[age if self.role=="phased" else -1]
            target[:5]+=self.adjustment(key)
        out=np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
        self.calls+=1
        self.cpu+=process_time()-at
        return out


def play():
    p=seal()
    base.source.motor.worker([0])
    def sentinel():
        c=next(c for c in base.seal()["held"] if c["id"]==10151)
        orig=_read(base.ROOT/"held-10151-residual.json.gz")
        with patch.object(base.source,"far",base.local.partner),patch.object(base.local.court.actor,"Player",base.Player):
            r=base.local.court.native(c,base.seal()["shots"]["10151"],"residual")["record"]
        if any(digest_json(orig[n])!=digest_json(r[k]) for n,k in
               (("commands","actions"),("events","events"),("placements","placements"))):
            raise ValueError("Known starting pose or dynamics failed")
        return orig["summary"]["legal"]
    before=sentinel()
    for i,c in enumerate(p["assessment"]):
        for role in (("residual","pooled","phased") if i<8 else ("residual","phased")):
            path=ROOT/f"streak-{i:02d}-{role}.json.gz"
            d=_read(path) if path.exists() else dict(points=[],complete=False,plan=_hash(PLAN),weights=_hash(WEIGHTS))
            if d["plan"]!=_hash(PLAN) or d["weights"]!=_hash(WEIGHTS):
                raise ValueError("Changed frozen point")
            count=incumbent.match.verify_stream(d,p,i)
            while not d["complete"]:
                j=len(d["points"])
                card,shot=incumbent.match.serve(p,i,j)
                original=base.Player if role=="residual" else Player
                with patch.object(base.source,"far",base.local.partner),patch.object(base.local.court.actor,"Player",original):
                    tape=base.local.court.native(card,shot,role)
                r=tape["record"]
                counter=incumbent.match.PointCounter(count)
                counter.observe(r["events"])
                scored=counter.finish()
                row=dict(point_index=j,card=card,shot=shot,actions=r["actions"],events=r["events"],placements=r["placements"],**scored)
                census=incumbent.native.native_stats(r["events"])
                if incumbent.native.update_count(count,census)["closing"]!=scored["closing_count"]:
                    raise ValueError("Disagreement in earned scores")
                count=scored["closing_count"]
                d["points"].append(row)
                d.update(complete=scored["reason"]=="arm_fault",returns=count)
                incumbent.match.verify_stream(d,p,i)
                _write(path,d)
            print(i,c["id"],role,count,flush=True)
    after=sentinel()
    roles={}
    for role,n in (("residual",24),("phased",24),("pooled",8)):
        values=[_read(ROOT/f"streak-{i:02d}-{role}.json.gz")["returns"] for i in range(n)]
        roles[role]=dict(n=n,scores=values,median=float(np.median(values)),total=sum(values),zeros=values.count(0),best=max(values))
    _write(ROOT/"results.json",dict(roles=roles,known_game_before=before,known_game_after=after))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","play"))
    globals()[parser.parse_args().mode]()
