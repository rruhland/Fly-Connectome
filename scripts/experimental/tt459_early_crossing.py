"""Acquire a pre-bounce direct paddle response to a rightward crossing ray."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt456_retained_returns as prior
from .tt19_view_full_game import digest_json
from .tt395_optical_board import BodyMap
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt459_early_crossing")
TRAIN, HELD = 15412, 6884
motor = prior.motor
Actor = motor.Actor
DEPTH = -1.51
# yaw bias, wrist pitch, roll, forward-swing amplitude, center height adjustment
# Select only on TRAIN. The first true return fixes the whole feedback law.
FIRST = (
    (0., 1.30, .10, .22, 0.),
    (-.13, 1.30, .10, .22, 0.),
    (-.21, 1.28, .22, .27, 0.),
    (.12, 1.30, .17, .23, 0.),
    (-.12, 1.33, -.10, .25, -.04),
    (-.15, 1.35, .35, .21, .03),
    (0., 1.16, .11, .23, -.05),
    (-.08, 1.36, .04, .32, -.08),
)


def ray(x):
    return float(x[0]+(DEPTH-x[1])*x[3]/x[4])


def early(x):
    return (x is not None and .22 < x[1] < 1.24 and x[0] < -.22
            and x[4] < -2.3 and x[3] > .75
            and .19 < x[3]/-x[4] < .42 and .182 < ray(x) < .49)


class Crossing:
    """One continuing motor feedback policy, not a queue or a dynamics rollout."""
    def __init__(self, params):
        self.params = params
        self.previous_ray = self.target = None
        self.had_outgoing = False
        self.on = False
        self.started = False
        self.trace = []

    def command(self, t, x, q, ref, stride, lo, hi, u):
        outward = x is not None and x[4] > 1.75 and x[1] > .12
        if outward:
            self.had_outgoing = True
            if self.started:
                self.on = False
        if not self.started and self.had_outgoing and early(x):
            r = ray(x)
            if self.previous_ray is not None and abs(self.previous_ray-r) < .083:
                self.on = self.started = True
                self.target = .5*(self.previous_ray+r)
            self.previous_ray = r
        elif not self.started:
            self.previous_ray = None
        if not self.on or x is None or x[4] >= -1.:
            return u
        if x[1] < -1.75:
            self.on = False
            return u
        # Online extrapolation to an ordinary blade-depth plane. Prior to bounce
        # the depth/lateral ratio is less noisy than either speed separately.
        r = ray(x)
        if .15 < r < .54:
            self.target += np.clip(.32*(r-self.target),-.023,.023)
        yaw, pitch, roll, drive, lift = self.params
        final = float(np.clip((-x[1]-1.12)/.36,0.,1.))
        # Direct camera-to-pose feedback with a fast forward release near the
        # approaching ball. Body feedback comes from measured q and prior ref.
        goal = np.array([-.10-3.12*self.target+yaw-.10*final,
                         -1.745, -1.67+lift+drive*final,
                         pitch-drive*.65*final, roll+.17*final])
        # Unlike a rate tap, held error can advance reference before bounce and
        # automatically stops driving a joint once the real body catches up.
        v = np.clip(1.85*(goal-ref[:5])+.66*(goal-q[:5]),-.8,.8)
        lo_u = np.maximum(-.8,(lo[:5]-ref[:5])/stride[:5])
        hi_u = np.minimum(.8,(hi[:5]-ref[:5])/stride[:5])
        actual = u.copy()
        actual[:5] = np.clip(v,lo_u,hi_u)
        self.trace.append(dict(tick=t, target=self.target, actual=(actual-u).tolist()))
        return actual


def play(card, shot, params=None, late_field=None):
    built = []

    class EarlyActor(Actor):
        def __init__(self,w,field):
            super().__init__(w,field)
            self.route = Crossing(params) if not built and params is not None else None
            built.append(self)

        def command(self,x,q,ref,stride,lo,hi):
            u,k,p = super().command(x,q,ref,stride,lo,hi)
            if self.route is not None:
                u = self.route.command(self.t,x,q,ref,stride,lo,hi,u)
                self.rows[-1][-1] = u.tolist()
            return u,k,p

    with patch.object(motor,"Actor",EarlyActor):
        point = motor.play(motor.WORLD[0],card,shot,"entry" if late_field is None else "proposal",late_field)
    assert len(built)==2
    point["early"] = built[0].route.trace if built[0].route is not None else []
    assert all(a==j[-1] for a,j in zip(point["actions"],point["public"],strict=True))
    return point


def compact(row, body, base):
    delivery = row["placements"]["delivered"][0]
    before = base["placements"]["delivered"][0]
    if prior.arrival(row["events"],delivery)!=prior.arrival(base["events"],before):
        raise ValueError("The intervention did not preserve the actual incoming ball")
    t = next((i for i,(a,b) in enumerate(zip(base["actions"],row["actions"])) if a!=b),None)
    n = before["near_bounce"]["step"]
    if t is not None and t <= before["far_contact"]["step"]:
        raise ValueError("Changed action before the observed opponent stroke")
    samples = [(x,q) for _,x,q,_,_ in row["public"] if x is not None and -1.81<x[1]<-1.25 and x[4]<-1.]
    delta = []
    if samples:
        x,q = map(np.asarray,zip(*samples,strict=True))
        delta = list(np.linalg.norm(x[:,:3]-body.predict(q)[:,:3],axis=1))
    return dict(grade=prior.grade(row),first=rally_outcomes(row["events"])[0],
                compact=prior.compact(row),touch=delivery["near_contact"],
                first_change=t,lead_ticks=None if t is None else n-t,
                optical_center_gap_m=float(min(delta)) if delta else None,
                max_yaw=float(min(z[2][0] for z in row["public"])),
                terminal=row["events"][-1])


def train(deck):
    f = ROOT/"practice.json.gz"
    plan = ROOT/"protocol.json"
    src = ROOT/"training-original.json.gz"
    if not src.exists():
        c = card(deck,TRAIN)
        _write(src,play(c,deck["shots"][str(TRAIN)]))
    base = _read(src)
    expected = next(r["before"] for r in _read(prior.ROOT/"new-games.json.gz")["rows"] if r["id"]==TRAIN)
    assert prior.compact(base)==expected
    protocol = dict(training_id=TRAIN,locked_transfer_id=HELD,baseline=_hash(src),
                    controller=_hash(Path(__file__)),source_plan=_hash(prior.PLAN),
                    fixed_first_parameters=FIRST,mode="stop at first official earned opening",
                    physical_budget=24)
    if not plan.exists():
        _write(plan,protocol)
    assert digest_json(_read(plan))==digest_json(protocol)
    buffer = _read(f) if f.exists() else dict(protocol=_hash(plan),rows=[])
    assert buffer["protocol"]==_hash(plan)
    body = BodyMap()
    c = card(deck,TRAIN)
    for i in range(protocol["physical_budget"]):
        if i < len(buffer["rows"]):
            q = buffer["rows"][i]
        else:
            u = candidate(buffer["rows"],i)
            row = play(c,deck["shots"][str(TRAIN)],u)
            q = dict(params=u, audit=compact(row,body,base), point=row)
            buffer["rows"].append(q)
            _write(f,buffer)
            v = q["audit"]
            print("train",i,[round(a,3) for a in u],v["first_change"],v["grade"],v["optical_center_gap_m"],
                  None if v["touch"] is None else v["touch"]["ball"],flush=True)
        if q["audit"]["grade"]["opening"]==1:
            model = dict(params=q["params"],source=TRAIN,transfer_id=HELD,practice_hash=_hash(f),index=i,
                         measured=q["audit"])
            _write(ROOT/"model.json",model)
            return


def candidate(rows,i):
    if i<len(FIRST):
        return list(FIRST[i])
    # Select physical action variations, not hidden simulated landing predictions.
    usable=sorted(rows,key=lambda q:(q["audit"]["touch"] is None,
                                    q["audit"]["optical_center_gap_m"] or 1.))
    best = np.asarray(usable[(i-len(FIRST))%min(3,len(usable))]["params"])
    rng = np.random.default_rng([4591203,i])
    scales = np.array([.13,.15,.21,.13,.08])
    return (best+rng.normal(size=5)*scales).tolist()


def card(deck, ident):
    return next(c for c in deck["assessment"] if c["id"]==ident)


def assess(deck):
    model = _read(ROOT/"model.json")
    assert _hash(ROOT/"practice.json.gz")==model["practice_hash"]
    c = card(deck,HELD)
    s = deck["shots"][str(HELD)]
    base = play(c,s)
    expected = next(r["before"] for r in _read(prior.ROOT/"new-games.json.gz")["rows"] if r["id"]==HELD)
    assert prior.compact(base)==expected
    after = play(c,s,model["params"])
    a = compact(after,BodyMap(),base)
    _write(ROOT/"transfer.json.gz",dict(model=_hash(ROOT/"model.json"),id=HELD,
           audit=a,before=base,after=after))
    print("transfer",HELD,a["first_change"],a["grade"],a["first"],flush=True)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("stage",choices=("train","transfer"))
    parser.add_argument("--core",type=int,default=1)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    motor.worker([args.core])
    (train if args.stage=="train" else assess)(prior.seal())
