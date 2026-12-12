"""Explore one scalar per movement and assign credit to the randomized intervention."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from . import tt635_earned_preparation as B, tt630_movement_credit as previous
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt636_exploration")
PLAN = ROOT/"protocol.json"
ROLES = ("carry","reset","random","frozen")
T,J,A = previous.T,B.J,B.A
STEP = .20
AMPLITUDE = .16
SALT = 636129


def explore(k):
    # Common random numbers for identical public inputs. Repeated exact inputs
    # would receive the same sign and are counted explicitly during audit.
    return 1 if int(digest_json([SALT,k.tolist()])[:2],16)<128 else -1


class Memory:
    def __init__(self,role,state=None):
        self.role = role
        self.n = self.wins = 0
        self.w = np.zeros(22)
        if state is not None:
            self.w[:] = state["w"]
            self.n,self.wins = state["n"],state["wins"]

    def state(self):
        return dict(w=self.w.tolist(),n=self.n,wins=self.wins)

    def decide(self,k,f):
        sign = 0 if self.role=="frozen" else explore(k)
        mean = float(np.clip(.5+self.w@f,.2,.8))
        return mean+AMPLITUDE*sign,dict(sign=sign,feature=f.tolist())

    def update(self,e,legal):
        if self.role not in ("carry","reset") or e is None:
            return
        advantage = float(legal)-(4+self.wins)/(5+self.n)
        self.w += STEP*advantage*e["sign"]*np.array(e["feature"])
        self.n += 1
        self.wins += int(legal)


class Model:
    def __init__(self,data):
        self.prior = J.Prior(data["x"],data["y"])
        self.keys = data["keys"]
        self.beta = data["base"]
        self.center = self.prior.x.mean(0)

    def output(self,k,q,memory):
        estimate = self.prior.predict(k)+J.kernel(k[None],self.keys)[0]@self.beta
        gain,eligibility = memory.decide(k,previous.code(k,self.center))
        return q[:5]+estimate.reshape(B.N,5),gain,eligibility


class Player(previous.Player):
    def award(self,legal):
        e = self.active["e"] if self.active else None
        self.memory.update(e,legal)
        self.updates.append(dict(t=self.tick-1,legal=legal,eligibility=e,onset=self.active["start"] if self.active else None))
        self.active = None
        self.waiting = False

    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        if self.active is None and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            k = J.key(x,q,ref,self.past)
            y,gain,e = self.model.output(k,q,self.memory)
            self.active = dict(start=self.tick,y=y,gain=gain,e=e,expired=False)
            self.windows.append(dict(t=self.tick,memory=digest_json(self.memory.state()),k=k.tolist(),
                                     q=q.tolist(),gain=gain,forecast=y.tolist(),ticks=[]))
        v = u
        a = self.active
        if a:
            j = self.tick-a["start"]
            if x is not None and x[4]>.85:
                a["expired"] = True
            if not a["expired"] and j<B.N and x is not None and x[4]<-.85:
                request = np.clip((np.clip(a["y"][j],lo[:5],hi[:5])-ref[:5])/stride[:5],-.8,.8)
                v = u.copy()
                v[:5] = (1-a["gain"])*u[:5]+a["gain"]*request
                self.windows[-1]["ticks"].append(dict(t=self.tick,stock=u[:5].tolist(),ref=ref[:5].tolist()))
        self.past = q.copy()
        self.changed += int(max(abs(v-u))>=.025)
        self.tick += 1
        self.extra_cpu += process_time()-start
        return v


def context():
    loader = SimpleNamespace(MODEL=B.MODEL,Forecast=Model,check=B.check,segments=previous.OLD_FORECAST.segments)
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Memory=Memory,Player=Player,ROLES=ROLES,
                          old=SimpleNamespace(path=previous.stock),forecast=loader)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    B.check()
    source = B.ROOT/"summary.json"
    proof = B.ROOT/"signed.json"
    assert "base" in _read(source)["advance"] and _read(proof)["summary"]==_hash(source)
    deck = _read(previous.PLAN)["deck"]
    files = [Path(__file__),Path(previous.__file__),Path(T.__file__),Path(previous.audit.__file__),
             previous.PLAN,B.PLAN,B.MODEL,source,proof,*[previous.stock(None,i,None) for i in range(24)]]
    used = {v["id"] for v in B.T.check()["cases"]}|{c["release"] for c in B.check()["cases"]}
    assert not any(used.intersection(pt["card"]["id"] for pt in _read(f)["points"]) for f in files[-24:])
    _write(PLAN,dict(deck=deck,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,method="Repeat complete historical TT571 starts. Use TT635 base-only preparation at each "
            "public cue. Frozen tracks with half live feedback. Others use an equal-chance signed perturbation "
            "of 0.16 to the weight of the entire movement, fixed by a hash of the public cue for matched inputs. "
            "Reset and carry learn the mean weight from reward minus the prior success rate times signed "
            "perturbation direction and unit length public features. Random uses identical exploration with no "
            "learning. Opponent misses continue. No teacher, branch or privileged input during the games.",
        gate="Carry must exceed TT553, frozen, reset and random on median and total, no more immediate failures "
             "than TT553. Seek a repeat on separate historical arrivals before new qualification. Report all "
             "roles even if exploration is worse than no intervention."))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design",*ROLES])
    v = ap.parse_args().mode
    if v=="design":
        design()
    else:
        with context():
            T.run(v)
