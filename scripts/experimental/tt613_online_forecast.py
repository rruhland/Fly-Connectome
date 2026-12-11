"""Test online credit for overlapping movement forecasts on complete historical streaks."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt612_overlap as forecast, tt583_whole as old, tt571_consolidation as game
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

A = forecast.A
ROOT = Path("artifacts/tt613_online_forecast")
PLAN = ROOT/"protocol.json"
ROLES = ("carry","reset","frozen")
H = forecast.H


class Memory:
    """Bounded reward-modulated changes to confidence in each forecast horizon per joint."""
    def __init__(self,role,state=None):
        self.role = role
        self.logits = np.zeros((H,5))
        self.wins = 0
        self.n = 0
        if state is not None:
            self.logits[:] = state["logits"]
            self.wins,self.n = state["wins"],state["n"]

    def state(self):
        return dict(logits=self.logits.tolist(),wins=self.wins,n=self.n)

    def combine(self,proposals):
        if not self.logits.any():
            return np.mean(proposals,axis=0)
        weights = np.exp(self.logits[:len(proposals)])
        return (proposals*weights).sum(axis=0)/weights.sum(axis=0)

    def update(self,eligibility,legal):
        if self.role=="frozen" or eligibility is None:
            return
        advantage = float(legal)-(4+self.wins)/(5+self.n)
        self.logits = np.clip(self.logits+.5*advantage*np.asarray(eligibility),-1.1,1.1)
        self.wins += int(legal)
        self.n += 1


class Player(game.Policy):
    def __init__(self,model,memory):
        super().__init__(None)
        self.clock = A.phase_player()
        self.model = model
        self.memory = memory
        self.waiting = False
        self.active = None
        self.window = deque(maxlen=H)
        self.updates = []

    def award(self,legal):
        change = None
        if self.active is not None and self.active["count"]:
            change = (self.active["trace"]/self.active["count"]).tolist()
        self.updates.append(dict(t=self.tick-1,legal=legal,eligibility=change,
                                 onset=self.active["start"] if self.active else None))
        self.memory.update(change,legal)
        self.active = None
        self.waiting = False
        self.window.clear()

    def hear(self,sides):
        for side in sides:
            if side==-1:
                assert not self.waiting
                self.waiting = True
            elif side==1 and self.waiting:
                self.award(True)

    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        prev = q if self.past is None else self.past
        if self.active is None and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            self.active = dict(start=self.tick,trace=np.zeros((H,5)),count=0,expired=False)
            self.windows.append(dict(t=self.tick,memory=digest_json(self.memory.state())))
        v = u
        if self.active is not None:
            a = self.active
            if (x is not None and x[4]>.85) or self.tick-a["start"]>=20:
                a["expired"] = True
            if a["expired"] or x is None or x[4]>=-.85:
                self.window.clear()
            else:
                key = forecast.segments.feature(x,q,ref,prev)
                self.window.append(q[:5]+stride[:5]*self.model.query(key))
                proposals = np.array([f[j] for j,f in enumerate(reversed(self.window))])
                target = self.memory.combine(proposals)
                request = np.clip((np.clip(target,lo[:5],hi[:5])-ref[:5])/stride[:5],-.8,.8)
                v = u.copy()
                v[:5] = .5*(u[:5]+request)
                if len(proposals)>1:
                    # Credit each movement forecast for support of the signed action
                    # actually issued, then center within joint and available horizons.
                    feasible = np.clip((np.clip(proposals,lo[:5],hi[:5])-ref[:5])/stride[:5],-.8,.8)
                    error = abs(feasible-v[:5])
                    a["trace"][:len(error)] += error.mean(axis=0)-error
                    a["count"] += 1
        self.past = q.copy()
        self.changed += int(max(abs(v-u))>=.025)
        self.tick += 1
        self.extra_cpu += process_time()-start
        return v


def point(card,shot,j,count,model,memory):
    actor = Player(model,memory)
    arena = A.S.M.WORLD[0][0]
    original = arena.exchange
    def relay(*args,**kwargs):
        z = original(*args,**kwargs)
        actor.hear([int(e["side"]) for e in z[-1]["events"] if e["kind"]=="legal_return"])
        return z
    with patch.object(arena,"exchange",relay):
        r = game.episode(card,shot,j,count,actor)
    if r["reason"]=="arm_fault" and actor.waiting:
        actor.award(False)
    outcomes = [y["reward"] for y in rally_outcomes(r["events"]) if y["reward"] is not None]
    if outcomes!=[float(y["legal"]) for y in actor.updates]:
        raise ValueError("Credit diverged from public score")
    return dict(r,credit=actor.updates)


def design():
    ROOT.mkdir(exist_ok=True)
    p = forecast.check()
    if "overlap" not in _read(forecast.ROOT/"summary.json")["advance"]:
        raise ValueError("Opening gate not passed")
    deck = _read(old.PLAN)["deck"]
    ids = {c["id"] for c in p["cases"]}|set(p["sources"])
    assert len(deck["assessment"])==24 and not ids.intersection(c["id"] for c in deck["assessment"])
    pins = [Path(__file__),old.PLAN,forecast.PLAN,forecast.MODEL,forecast.ROOT/"summary.json",
            *[old.path("fresh",i,"stock") for i in range(24)]]
    plan = dict(deck=deck,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
                roles=list(ROLES),history="Complete historical TT583 starts in original order, stock archive verified. "
                "Use TT612 on every public onset. Carry updates between games vs reset at start only vs no updates. "
                "Keep counts on opponent misses and finish each streak only after an arm failure.",
                gate="Proceed to independent work on adaptation only if carried median exceeds stock with no extra zeros "
                     "and total exceeds reset and frozen. Keep individual paired gains and losses.")
    if PLAN.exists() and _read(PLAN)!=plan:
        raise ValueError("Changed protocol")
    _write(PLAN,plan)


def path(role,i):
    return ROOT/f"{role}-{i:02}.json.gz"


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p["pins"].items())
    forecast.check()
    return p


def run(role):
    p = check()
    deck = p["deck"]
    A.S.C.worker([ROLES.index(role)])
    with np.load(forecast.MODEL) as data:
        model = forecast.Forecast(data)
    memory = Memory(role)
    for i in range(24):
        if role=="reset":
            memory = Memory(role)
        dest = path(role,i)
        if dest.exists():
            z = _read(dest)
            assert z["protocol"]==_hash(PLAN) and z["start"]==memory.state() and z["role"]==role
            memory = Memory(role,z["end"])
        else:
            z = dict(protocol=_hash(PLAN),role=role,index=i,points=[],returns=0,complete=False,start=memory.state())
        A.S.match.verify_stream(z,deck,i)
        while not z["complete"]:
            if z.get("censored"):
                raise ValueError("Unresolved native timeout")
            j = len(z["points"])
            card,shot = A.S.match.serve(deck,i,j)
            one = point(card,shot,j,z["returns"],model,memory)
            z["points"].append(one)
            z.update(end=memory.state())
            if one["reason"]=="timeout":
                z["censored"]=True
                _write(dest,z)
                raise ValueError("Unresolved native timeout")
            z.update(complete=one["reason"]=="arm_fault",returns=one["closing_count"])
            A.S.match.verify_stream(z,deck,i)
            _write(dest,z)
        print(role,i,z["returns"],memory.n,flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=("design",*ROLES))
    arg = ap.parse_args().mode
    design() if arg=="design" else run(arg)
