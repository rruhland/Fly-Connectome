"""Learn which actually paid direct movement to try after real scoreless points."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt129_failed_context as prior
from .tt49_cumulative_memory import load_rows
from .tt4_transfer_trial import _hash, _read, _write

tt, mpc, course, season = prior.tt, prior.mpc, prior.course, prior.season
ContinuePlayer = prior.ContinuePlayer
ROOT = Path("artifacts/tt135_paid_exploration")
PLAN, OUT = ROOT / "protocol.json", ROOT / "practice.json.gz"
REDRAW = ROOT / "redraw.json.gz"
CHECKPOINTS = ROOT / "checkpoints"
PAST = Path("artifacts/tt111_fresh_continuation")
SOURCES = (season.ROOT / "learning-48.json.gz", tt.CARRY)
CASES = ((PAST / "before-live.json.gz", 20, 7776), (PAST / "before-live.json.gz", 10, 6500),
         (PAST / "live.json.gz", 91, 3431), (season.ROOT / "before.json.gz", 23, 10762),
         (PAST / "before-live.json.gz", 4, 11892))
SEED, CAP = 13519753, 10  # five own returns at most, opening is excluded by the scorer
MODES = ("stock", "schedule", "feedback")
NAMES = ("foundation", "season", "continuation")
DISTANCE_SCALE = np.array([.080,.087,.053,.39,.62,.55,.38,.38,.38,.44,.49,.15,.15,.15,.17,.18])
STATE_WEIGHT = mpc.OPEN_NORM / DISTANCE_SCALE
MAX_DISTANCE = 1.35
MATCH = .74


def fields(p):
    return p.with_suffix("").with_suffix(".npz")


def seal():
    if PLAN.exists():
        return preflight()
    rng = np.random.default_rng(SEED)
    items = []
    for j, (p, n, i) in enumerate(CASES):
        data = _read(p)
        c, r = data["cards"][n], data["rows"][n]
        x = r["placements"]["delivered"][0]
        if c["id"]!=i or not x["near_contact"] or not x["receive_line"] or (r["score"]["learner"]>0)!=(j==len(CASES)-1):
            raise ValueError("Expected the preregistered touchable miss or routine control")
        future = rng.integers(1,2**30,size=8)
        cards = [dict(c, reply_seed=int(s)) for s in future[:4]]
        redraw = [dict(c, seed=int(s), reply_seed=int(t)) for s,t in zip(future[4::2],future[5::2],strict=True)]
        items.append(dict(id=i, original_index=n, provenance=str(p), shot=r["shot"],
                          repeat=cards, redraw=redraw, stratum="routine" if j==len(CASES)-1 else "miss"))
    groups = [list(map(int,rng.permutation(len(items)))) for _ in range(4)]
    paths = {p for p,_,_ in CASES}|set(SOURCES)|{fields(p) for p in SOURCES}
    paths.update((tt.CARRY,tt.CARRY_FIELDS,mpc.BANK,mpc.BANK.with_suffix(".json"),course.PRACTICE,
                  course.PRACTICE.with_suffix(".json"),course.OPTIC,season.fresh.RISK))
    result = dict(seed=SEED, cap=CAP, items=items, initial_order=groups[0], rounds=groups[1:],
        inputs={str(p):_hash(p) for p in sorted(paths)}, options=NAMES, cutoff=MAX_DISTANCE, key_distance=MATCH,
        rule="One shared stock zero-or-positive observation per context and then at most three matched ordinary native points."
             " First target is the same powered continuous draw, subsequent requests independently redraw. Separate live motor"
             " books after the common initial history. Both exploratory policies may issue one initially nearest paid movement per"
             " book on the first real inbound chance, only in a public context near a prior common physical miss. One actual"
             " option per game, no nominal accept/reject. The feedback arm uses local paid and missed outcomes while the matched"
             " scheduling control cycles options independent of its outcomes. No release identifier, true contact clock, or winning"
             " 7776 tape enters actor state. Stop after two rounds if no actual same-incoming miss becomes a return; otherwise finish"
             " three. Open independent new first/further draws on all contexts, frozen option selectors and stock book snapshots,"
             " only when feedback acquires at least two physically distinct rescue releases and does not lose a common paid routine opening.")
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,result)
    print("sealed",[r["id"] for r in items],groups,flush=True)
    return result


def preflight():
    p = _read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p["inputs"].items()):
        raise ValueError("Locked TT135 sources changed")
    if tuple(p["options"])!=NAMES or p["cutoff"]!=MAX_DISTANCE or p["key_distance"]!=MATCH or p["cap"]!=CAP:
        raise ValueError("Locked key and action identity changed")
    return p


def distances(keys, x):
    z = (np.asarray(keys)-x)*STATE_WEIGHT
    # Ball, attained joint position and current tracking lag are separate.
    return np.maximum.reduce([np.sqrt(np.mean(z[...,k:l]**2,axis=-1)) for k,l in ((0,3),(3,6),(6,11),(11,16))])


def checked_library(path, excluded):
    d = _read(path)
    with np.load(fields(path)) as v:
        base = int(v["serial"])-len(d["rows"])
    accepted = []
    for x,g,tag in load_rows(path):
        if tag[0]!="live" or not base<tag[1]<=base+len(d["rows"]):
            continue
        j = tag[1]-base-1
        if d["cards"][j]["id"] not in excluded:
            assert 1<=tag[2]<=d["rows"][j]["score"]["learner"]
            accepted.append((x,g,tag))
    if not accepted:
        raise ValueError("No independent physically credited sources")
    return accepted


class Portfolio:
    def __init__(self, actor, excluded):
        practice = _read(mpc.BANK.with_suffix(".json"))["practice"]
        found = [[r for r in actor.priors.rows if practice[r[2][0]]["card"]["id"] not in excluded]]
        found += [checked_library(p,excluded) for p in SOURCES]
        self.options = [(np.asarray([r[0] for r in book]),np.asarray([r[1] for r in book])) for book in found]

    def candidates(self, x, ref):
        result = {}
        for name,(keys,goals) in zip(NAMES,self.options,strict=True):
            d = distances(keys,x)
            # Archived optical depth is a causal phase coordinate. Do not
            # reuse a late archived fragment as an early full response.
            d[np.abs((keys[:,1]-x[1])*mpc.OPEN_NORM[1])>.12] = np.inf
            i = int(np.argmin(d))
            if d[i]>MAX_DISTANCE:
                continue
            origin = keys[i,6:11]*mpc.OPEN_NORM[6:11]+keys[i,11:16]*mpc.OPEN_NORM[11:16]
            path = goals[i].copy()
            correction = np.clip(ref[:5]-origin,-.25,.25)
            path[:,:5] += np.maximum(0.,1.-np.arange(len(path))/7.)[:,None]*correction
            path[:,5] = ref[5]
            result[name]=(float(d[i]),path)
        return result


class Values:
    def __init__(self, initial, history=()):
        self.initial = list(initial)
        self.history = list(history)

    def nearby(self, records, x):
        use = [r for r in records if r.get("key") is not None]
        if not use:
            return []
        d = distances([r["key"] for r in use],x)
        return [r for r,j in zip(use,d,strict=True) if j<=MATCH]

    def pick(self, x, options, kind, frozen):
        at = self.nearby(self.initial,x)
        if not at or any(v["paid"] for v in at) or not options:
            return None
        past = self.nearby(self.history,x)
        candidate = sorted(options,key=lambda a:(options[a][0],NAMES.index(a)))
        if kind=="schedule":
            if frozen:
                return candidate[0]
            return candidate[len(past)%len(candidate)]
        wins, losses = defaultdict(int), defaultdict(int)
        for r in past:
            if r.get("issued") and r.get("choice"):
                (wins if r["paid"] else losses)[r["choice"]] += 1
        known = [k for k in candidate if wins[k]>losses[k]]
        if known:
            return min(known,key=lambda k:(losses[k]-wins[k],candidate.index(k)))
        if frozen:
            return None
        return min(candidate,key=lambda k:(losses[k],candidate.index(k)))


class Credit(prior.Credit):
    pass


class Actor(ContinuePlayer):
    def __init__(self, *args, **kw):
        super().__init__(*args,**kw)
        self.priors.on_pay = self.pay

    def begin(self):
        super().begin()
        self.decision, self.path, self.ended = None, None, False

    def pay(self):
        if self.decision is not None and self.decision["paid"] is None:
            self.decision["paid"] = True
        self.ended = True

    def missed(self, tape):
        if self.decision is not None and self.decision["paid"] is None:
            self.decision["paid"] = False
        self.ended = True

    def step(self,tick,eye,x,q,ref,base):
        stock = super().step(tick,eye,x,q,ref,base)
        if not self.ended and self.decision is None and x is not None and x[4] < -1.2 and -.98<x[1]<-.65 and x[2]>.77:
            eta = (x[1]+1.53)/-x[4]
            if .10<=eta<=.29:
                key = mpc.query(x,q,ref)
                choices = self.portfolio.candidates(key,ref)
                option = self.values.pick(key,choices,self.kind,self.frozen) if self.kind in MODES[1:] else None
                self.decision = dict(tick=tick,key=key.tolist(),choice=option,paid=None,issued=0,
                                     support={k:d for k,(d,g) in choices.items()},
                                     nominal_previous=self.notes[-1].get("robust") if self.notes else None)
                if option is not None:
                    self.path = choices[option][1]
        if self.path is None or self.ended:
            return stock
        j = tick-self.decision["tick"]
        if j>=24 or (x is not None and x[4]>.9):
            self.path = None
            return stock
        out = self.path[min(j,len(self.path)-1)]
        self.decision["issued"] += int(np.max(abs(out-stock))>1e-5)
        return out


def restore(actor, r):
    p = ROOT / r["checkpoint"]
    course.resume(actor,p,dict(rows=[None]*(r["serial"]-1)+[r],checkpoint_sha256=r["checkpoint_sha256"]))


class Session:
    def __init__(self, plan):
        self.plan = plan
        self.ready = np.asarray(_read(mpc.BANK.with_suffix(".json"))["ready"])
        with np.load(mpc.BANK) as f:
            self.raw = mpc.DeepField(f,"local")
        self.plant = mpc.arena()
        self.camera,self.rig,*self.limits = mpc.resources(self.plant)
        exclude = {j["id"] for j in plan["items"]}
        rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
        with patch.object(mpc,"Fragments",lambda a,b:Credit(a,b,practice=[course.PRACTICE],held=exclude)):
            self.actor = Actor(mpc.BANK,self.raw,coverage=rank,variant="elastic",budget=28)
        self.actor.portfolio = Portfolio(self.actor,exclude)
        self.libraries = {name:len(bank) for name,(bank,_) in zip(NAMES,self.actor.portfolio.options,strict=True)}

    def play(self, item, card, arm, initial, history, last, *, persist=None, frozen=False):
        a = self.actor
        if last is None:
            tt.resume(a,tt.CARRY)
        else:
            restore(a,last)
        a.kind, a.values, a.frozen = arm, Values(initial,history), frozen
        n = self.plant.launches
        r = mpc.play(self.plant,self.camera,self.rig,*self.limits,self.ready,card,item["shot"],self.raw,
                     a,course.OPTIC,"live",CAP)
        r["decision"] = a.decision
        o = r["placements"]["delivered"]
        paid = bool(o and o[0]["near_landed"])
        if paid!=bool(r["score"]["learner"]) or (o and a.decision is not None and a.decision["paid"]!=paid):
            raise ValueError("First ordinary referee outcome did not match policy feedback")
        if self.plant.launches!=n+1 or any(v["draw"]!="random" or v["target"]!=list(tt.draw(card,j,"random",None)[0])
              for j,v in enumerate(r["placements"]["requested"])):
            raise ValueError("Continuous opponent or single physical launch changed")
        if not paid and r["memory"]["before"]!=r["memory"]["after"]:
            raise ValueError("Unpaid movement altered the ordinary motor fragments")
        if persist is not None:
            p = CHECKPOINTS / (persist+".npz")
            r["serial"] = a.serial
            r["checkpoint"] = str(p.relative_to(ROOT))
            r["checkpoint_sha256"] = course.save(a,p)
        print("trial", persist or arm, item["id"], r["score"]["learner"],
              None if a.decision is None else (a.decision["choice"],a.decision["issued"],a.decision["support"]),
              round(r["runtime_cpu_s"],1),flush=True)
        return r

    def close(self):
        self.actor.close()
        self.camera.renderer._gl_context.make_current()
        self.camera.close(); self.plant.close()


def decision(r):
    return () if r.get("decision") is None or r["decision"]["paid"] is None else (r["decision"],)


def comparison(row, baseline):
    i = row["index"]
    original = next(v["native"] for v in baseline if v["index"]==i)
    a = row["arms"]["stock"]
    p = {}
    for k in MODES[1:]:
        b = row["arms"][k]
        same = prior.incoming(a,b) and prior.incoming(original,b)
        ascore,bscore = (bool(v["score"]["learner"]) for v in (a,b))
        at = b["decision"]
        p[k]=dict(same_incoming=bool(same), stock=ascore, experiment=bscore,
                  initial=bool(original["score"]["learner"]),issued=bool(at and at["issued"]),
                  changed=next((t for t,(x,y) in enumerate(zip(a["actions"],b["actions"])) if x!=y),None))
    return p


def discovery(d, mode=None):
    return {r["id"] for r in d["trials"] for k,v in r["matched"].items()
            if (mode is None or mode==k) and v["same_incoming"] and v["issued"] and not v["initial"] and not v["stock"] and v["experiment"]}


def eligible(d):
    return len(discovery(d,"feedback"))>=2 and not any(v["same_incoming"] and v["stock"] and not v["experiment"]
        for r in d["trials"] for v in (r["matched"]["feedback"],))


def practice(plan):
    p = _hash(PLAN)
    d = _read(OUT) if OUT.exists() else dict(protocol=p,initial=[],trials=[],complete=False)
    if d["protocol"]!=p:
        raise ValueError("A previous run used a different protocol")
    if d["complete"]:
        return
    CHECKPOINTS.mkdir(exist_ok=True)
    ready = _read(mpc.BANK.with_suffix(".json"))["ready"]
    with tt.school.enabled(),mpc.centered(ready):
        lab = Session(plan)
        try:
            d["libraries"] = lab.libraries
            last = d["initial"][-1]["native"] if d["initial"] else None
            for j in plan["initial_order"][len(d["initial"]):]:
                item = plan["items"][j]
                last = lab.play(item,item["repeat"][0],"initial",[],[],last,persist=f"common-{j}")
                d["initial"].append(dict(index=j,id=item["id"],native=last)); _write(OUT,d)
            initial = [o for r in d["initial"] for o in decision(r["native"])]
            for rd,order in enumerate(plan["rounds"]):
                if rd==2 and not discovery(d):
                    d["stop"] = "No same-arrival legal rescue from either option selector in two complete rounds"
                    break
                for j in order:
                    if any(r["round"]==rd and r["index"]==j for r in d["trials"]):
                        continue
                    item = plan["items"][j]
                    card = item["repeat"][rd+1]
                    arms = {}
                    for k in MODES:
                        history = [o for r in d["trials"] for o in decision(r["arms"][k])]
                        prev = d["trials"][-1]["arms"][k] if d["trials"] else d["initial"][-1]["native"]
                        arms[k]=lab.play(item,card,k,initial,history,prev,persist=f"{len(d['trials']):02}-{k}")
                    row = dict(round=rd,index=j,id=item["id"],card=card,arms=arms)
                    row["matched"] = comparison(row,d["initial"])
                    d["trials"].append(row); _write(OUT,d)
                print("completed round",rd,"actual rescue releases",sorted(discovery(d)),flush=True)
            d["complete"] = True; d["redraw_eligible"] = eligible(d); _write(OUT,d)
        finally:
            lab.close()


def redraw(plan):
    practice_doc = _read(OUT)
    if not practice_doc["complete"] or not practice_doc["redraw_eligible"]:
        print("No predeclared support for redraw",flush=True); return
    stamp = _hash(OUT)
    output = _read(REDRAW) if REDRAW.exists() else dict(practice=stamp,rows=[],complete=False)
    if output["practice"]!=stamp:
        raise ValueError("Changed learned option selectors")
    if output["complete"]:
        return
    initial = [o for r in practice_doc["initial"] for o in decision(r["native"])]
    memory = {k:[o for r in practice_doc["trials"] for o in decision(r["arms"][k])] for k in MODES}
    deck = [(item,c) for item in plan["items"] for c in item["redraw"]]
    ready = _read(mpc.BANK.with_suffix(".json"))["ready"]
    with tt.school.enabled(),mpc.centered(ready):
        lab = Session(plan)
        try:
            for item,c in deck[len(output["rows"]):]:
                arms={k:lab.play(item,c,k,initial,memory[k],practice_doc["trials"][-1]["arms"][k],frozen=True) for k in MODES}
                a=arms["stock"]
                exact={k:prior.incoming(a,b) for k,b in arms.items()}
                output["rows"].append(dict(id=item["id"],card=c,arms=arms,same_incoming=exact)); _write(REDRAW,output)
            output["complete"]=True; _write(REDRAW,output)
        finally:
            lab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["seal","practice","redraw"])
    a = p.parse_args()
    if a.stage=="seal":
        seal()
    else:
        globals()[a.stage](preflight())
