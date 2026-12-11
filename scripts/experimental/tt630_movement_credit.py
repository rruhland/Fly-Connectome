"""Transfer a direct reference predictor and learn its joint-by-time influence online."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt629_joint_projection as J, tt613_online_forecast as T, tt613_report as audit
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt630_movement_credit")
PLAN = ROOT/"protocol.json"
ROLES = ("carry","reset","frozen","prior")
A = T.A
SOURCE = A.ROOT/"protocol.json"
N = J.N
OLD_FORECAST = T.forecast


def stock(stage,i,role):
    return A.ROOT/f"frozen-fresh-{i:02}-tt553.json.gz"


def code(k,center):
    # Unit activation keeps the influence of a single response bounded.
    y = np.r_[1.,np.tanh(k-center)]
    return y/np.linalg.norm(y)


class Memory:
    def __init__(self,role,state=None):
        self.role = role
        self.n = self.wins = 0
        self.w = np.zeros((22,N*5))
        if state is not None:
            self.n,self.wins = state["n"],state["wins"]
            self.w[:] = state["w"]

    def state(self):
        return dict(n=self.n,wins=self.wins,w=self.w.tolist())

    def read(self,feature):
        return np.clip(feature@self.w,-.8,.8).reshape(N,5)

    def update(self,eligibility,legal):
        if self.role in ("prior","frozen") or eligibility is None:
            return
        advantage = float(legal)-(4+self.wins)/(5+self.n)
        self.w += .5*advantage*np.outer(eligibility["feature"],eligibility["influence"])
        self.n += 1
        self.wins += int(legal)


class Model:
    def __init__(self,data):
        self.prior = J.Prior(data["x"],data["y"])
        self.center = self.prior.x.mean(0)
        self.keys = data["keys"]
        self.coefficient = data["single"]

    def output(self,k,q,stride,memory):
        feature = code(k,self.center)
        estimate = self.prior.predict(k)
        if memory.role!="prior":
            estimate += J.kernel(k[None],self.keys)[0]@self.coefficient
        adjustment = memory.read(feature)
        y = q[:5]+estimate.reshape(N,5)+stride[:5]*adjustment
        return y,feature,adjustment


class Player(T.Player):
    def __init__(self,model,memory):
        T.game.Policy.__init__(self,None)
        self.clock = A.phase_player()
        self.model = model
        self.memory = memory
        self.active = None
        self.waiting = False
        self.updates = []

    def award(self,legal):
        a = self.active
        eligibility = None
        if a and "feature" in a:
            eligibility = dict(feature=a["feature"].tolist(),influence=a["influence"].tolist())
        self.memory.update(eligibility,legal)
        self.updates.append(dict(t=self.tick-1,legal=legal,eligibility=eligibility,onset=a["start"] if a else None))
        self.active = None
        self.waiting = False

    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        if self.active is None and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            self.active = dict(start=self.tick,expired=False)
            self.windows.append(dict(t=self.tick,memory=digest_json(self.memory.state())))
        a = self.active
        v = u
        if a is not None:
            j = self.tick-a["start"]-J.T.OFFSET
            if x is not None and x[4]>.85:
                a["expired"] = True
            if not a["expired"] and x is not None and x[4]<-.85 and 0<=j<N:
                if j==0:
                    k = J.key(x,q,ref,self.past)
                    y,f,delta = self.model.output(k,q,stride,self.memory)
                    a.update(y=y,feature=f,influence=np.zeros((N,5)))
                    self.windows[-1].update(k=k.tolist(),q=q.tolist(),stride=stride.tolist(),
                                           correction=delta.tolist(),forecast=y.tolist(),ticks=[])
                if "y" in a:
                    request = np.clip((np.clip(a["y"][j],lo[:5],hi[:5])-ref[:5])/stride[:5],-.8,.8)
                    v = u.copy()
                    v[:5] = .5*(v[:5]+request)
                    a["influence"][j] = v[:5]-u[:5]
                    self.windows[-1]["ticks"].append(dict(t=self.tick,ref=ref[:5].tolist(),stock=u[:5].tolist()))
        self.past = q.copy()
        self.changed += int(max(abs(v-u))>=.025)
        self.tick += 1
        self.extra_cpu += process_time()-start
        return v


def context():
    loader = SimpleNamespace(MODEL=J.MODEL,Forecast=Model,check=J.check,segments=OLD_FORECAST.segments)
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Memory=Memory,Player=Player,ROLES=ROLES,
                          old=SimpleNamespace(path=stock),forecast=loader)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    trained = J.check()
    history = J.ROOT/"summary.json"
    course = J.T.check()
    source = _read(SOURCE)["deck"]["fresh"]
    seen = {c["id"] for c in trained["cases"]+sum(course["groups"],[])}
    files = [SOURCE,history,J.PLAN,J.MODEL,Path(J.__file__),Path(T.__file__),Path(audit.__file__),
             Path(__file__),J.ROOT/"signed.json"]
    for i in range(24):
        f = stock("fresh",i,"stock")
        z = _read(f)
        assert z["complete"] and A.S.match.verify_stream(z,source,i)==z["returns"]
        assert not seen.intersection(pt["card"]["id"] for pt in z["points"])
        files.append(f)
    p = dict(deck=source,roles=ROLES,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
             method="Historical, previously played TT571 fresh group. Single TT629 selected after looking at "
                    "its following-offer results. Joint failed its own test. At public cue+5 predict a coherent "
                    "15-tick joint movement. Track the reference with equal live TT553 feedback. Update a normalized "
                    "linear associative memory in stride units. Store the signed rate difference actually issued "
                    "relative to the simultaneous TT553 suggestion per active joint and clock. Multiply by public "
                    "reward minus historical rate. Apply to subsequent forecasts by similarity in public state. "
                    "Run through every real arm fault with natural re-serves, no restarts of carry memory.",
             comparisons="Archived TT553 vs TT476 movement prior alone vs frozen single vs reset and carried "
                         "online updates starting at the identical single readout. All full scores and pairs.",
             gate="Carry must exceed stock, frozen and reset on total and median with no worse immediate failures "
                  "than stock. No more qualification play unless prior behavior is protected and opening faults fall.")
    _write(PLAN,p)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design",*ROLES])
    arg = ap.parse_args().mode
    if arg=="design":
        design()
    else:
        with context():
            T.run(arg)
