"""One TT459 refinement for a real forward impulse after successful early reach."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt459_early_crossing as e
from .tt395_optical_board import BodyMap
from .tt4_transfer_trial import _hash, _read, _write

LIMIT = 20
FIRST = (
    (-.04,1.28,.055,.26,-.045, .34,.14),
    (-.04,1.31,.025,.27,-.090, .43,.14),
    (-.12,1.27,.095,.24,-.110, .49,.17),
    (-.03,1.22,.015,.27,-.100, .39,.12),
    (0.,1.25,.015,.28,-.090, .30,.14),
    (-.08,1.25,.115,.31,-.070, .53,.17),
    (-.09,1.32,.025,.36,-.050, .34,.18),
    (-.02,1.26,-.105,.28,-.085, .43,.15),
)


class Finished(e.Crossing):
    def __init__(self,params):
        super().__init__(params[:5])
        self.finish = params[5:]
        self.previous_tick = None

    def command(self, t, x, q, ref, stride, lo, hi, u):
        base = super().command(t,x,q,ref,stride,lo,hi,u)
        if not self.trace or self.trace[-1]["tick"]!=t or x[1]>-.86:
            return base
        kick, turn = self.finish
        # As the continuously observed ball closes, extend shoulder and roll
        # inward. This changes an attained face velocity, not an after-hit act.
        ramp = float(np.clip((-x[1]-.86)/.59,0.,1.))
        add = np.zeros(5)
        add[1] = kick*ramp
        add[0] = -.39*kick*ramp
        add[4] = -turn*ramp
        lo_u = np.maximum(-.8,(lo[:5]-ref[:5])/stride[:5])
        hi_u = np.minimum(.8,(hi[:5]-ref[:5])/stride[:5])
        base[:5] = np.clip(base[:5]+2.3*add,lo_u,hi_u)
        self.trace[-1]["actual"] = (base-u).tolist()
        return base


def play(card, shot, params=None, late=None):
    with patch.object(e,"Crossing",Finished):
        return e.play(card,shot,params,late)


def departure(point):
    return next((j for j in point["events"] if j.get("collider")=="learner_racket" and j["kind"]=="separation"),None)


def feasibility(point):
    # Training diagnostics only. A rough scalar sorts the next physical attempts
    # based on achieved, not desired, ball departures. Used neither as reward
    # nor anywhere inside the online feedback. Actual native score selects model.
    s = departure(point)
    if s is None:
        return -5.
    x,y,z = s["ball"]
    vx,vy,vz = s["velocity"]
    if vy<=.2:
        return -4.+.10*vy
    # Project approximate flight to table with one net-height check.
    end=(vz+np.sqrt(max(0.,vz*vz+19.62*(z-.78))))/9.81
    tnet=-y/max(.2,.88*vy)
    znet=z+vz*tnet-4.905*tnet**2
    yt=y+.89*vy*end
    xt=x+.89*vx*end
    return float(min(1.12,yt)-1.35*max(0.,.925-znet)-2.1*max(0.,abs(xt)-.59)
                 -max(0.,yt-1.28)-.35*abs(xt))


def branch(rows,i):
    if i<len(FIRST):
        return list(FIRST[i])
    best = sorted(rows,key=lambda p:p["depart_proxy"],reverse=True)[(i-len(FIRST))%2]
    rng = np.random.default_rng([45935219,i])
    scale = np.array([.045,.08,.060,.085,.05,.085,.055])
    return (np.asarray(best["params"])+rng.normal(size=7)*scale).tolist()


def train(deck):
    root = e.ROOT
    p1 = root/"practice.json.gz"
    src = root/"training-original.json.gz"
    f = root/"finish-practice.json.gz"
    plan = root/"finish-protocol.json"
    assert len(_read(p1)["rows"])==24
    assert all(z["audit"]["grade"]["opening"]==0 for z in _read(p1)["rows"])
    base = _read(src)
    protocol = dict(training_id=e.TRAIN,locked_transfer_id=e.HELD,baseline=_hash(src),
                    training_receipts=_hash(p1), controller=_hash(Path(__file__)),
                    parent_controller=_hash(Path(e.__file__)), measured_plan=_hash(e.prior.PLAN),
                    fixed_first_parameters=FIRST,physical_budget=LIMIT)
    if not plan.exists():
        _write(plan,protocol)
    assert e.digest_json(_read(plan))==e.digest_json(protocol)
    data = _read(f) if f.exists() else dict(protocol=_hash(plan),rows=[])
    assert data["protocol"]==_hash(plan)
    body = BodyMap()
    c = e.card(deck,e.TRAIN)
    for i in range(LIMIT):
        if i < len(data["rows"]):
            q = data["rows"][i]
        else:
            u = branch(data["rows"],i)
            r = play(c,deck["shots"][str(e.TRAIN)],u)
            q = dict(params=u,audit=e.compact(r,body,base),point=r,depart_proxy=feasibility(r))
            data["rows"].append(q)
            _write(f,data)
            print("finish",i,[round(k,3) for k in u], q["audit"]["grade"],
                  round(q["depart_proxy"],3),
                  (departure(r) or {}).get("velocity"),r["events"][-1].get("reason"),flush=True)
        if q["audit"]["grade"]["opening"]==1:
            _write(root/"finish-model.json",dict(params=q["params"],source=e.TRAIN,
                   transfer_id=e.HELD,practice_hash=_hash(f), index=i, measured=q["audit"]))
            return


def transfer(deck):
    root = e.ROOT
    f = root/"finish-model.json"
    m = _read(f)
    assert _hash(root/"finish-practice.json.gz")==m["practice_hash"]
    c = e.card(deck,e.HELD)
    s = deck["shots"][str(e.HELD)]
    base = play(c,s)
    expected = next(r["before"] for r in _read(e.prior.ROOT/"new-games.json.gz")["rows"] if r["id"]==e.HELD)
    assert e.prior.compact(base)==expected
    after = play(c,s,m["params"])
    a = e.compact(after,BodyMap(),base)
    _write(root/"finish-transfer.json.gz",dict(model=_hash(f),id=e.HELD,audit=a,before=base,after=after))
    print("transfer",e.HELD,a["first_change"],a["grade"],a["first"], (departure(after) or {}).get("velocity"),flush=True)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("stage",choices=("train","transfer"))
    p.add_argument("--core",type=int,default=2)
    a = p.parse_args()
    e.motor.worker([a.core])
    (train if a.stage=="train" else transfer)(e.prior.seal())
