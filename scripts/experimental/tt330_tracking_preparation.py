"""Move toward the visually observed object's near future path without a learned stroke effect."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt323_partial_feedback as base
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt330_tracking_preparation")
PLAN=ROOT/"protocol.json"
DECK=ROOT/"short-plan.json"


class Tracking(base.Partial):
    def __init__(self, a, data, *args):
        super().__init__(a, {"labels":[], "body":data["body"]},*args)

    def propose(self,t,path,previous,q,dq,center,normal,J,Jn):
        previous_tick, old = previous
        delta = (t-previous_tick)*base.DT
        if not 2*base.DT-1e-9 <= delta <= 4*base.DT+1e-9 or min(len(path),len(old))<2:
            return None
        # Penalize unnecessary blade rotation while bringing its center toward the ball.
        # No preferred striking face, outgoing direction, speed, or return target is supplied.
        kinematics = np.vstack([J,.12*Jn])
        inverse = np.linalg.solve(kinematics.T@kinematics + .06**2*np.eye(5),kinematics.T)
        best = None
        for horizon in base.HORIZONS:
            current = base.motion.flight_at(path,horizon)
            past = base.motion.flight_at(old,horizon+delta)
            if current is None or past is None:
                continue
            uncertainty = np.linalg.norm(current[:3]-past[:3])
            if uncertainty>.034 or np.linalg.norm(current[3:]-past[3:])>.70:
                continue
            position = .5*(current[:3]+past[:3])
            gap = position-center
            if np.linalg.norm(gap)>.64:
                continue
            desired = inverse@np.r_[1.18*gap/max(.11,horizon),np.zeros(3)]
            attained = base.step_bound(desired,dq,self.rate,self.acc)
            dt = min(.18,horizon)
            mean_rate = .53*np.clip(desired,*self.rate)+.47*attained
            travel = J@np.clip(mean_rate,(self.lo-q)/dt,(self.hi-q)/dt)*dt
            remaining = np.linalg.norm(gap-travel)
            score = remaining-.13*(np.linalg.norm(gap)-remaining)
            if best is None or score<best["score"]:
                best=dict(tick=t,clock=t*base.DT+horizon,eta=float(horizon),desired=desired,limited=attained,
                          aim=position,remaining_from_partial_m=float(remaining),
                          achieved_linear_proxy_m=float(np.linalg.norm(travel)),echo_risk_proxy_mps=None,
                          two_frame_ball_disagreement_m=float(uncertainty),score=float(score))
        return best


def seal():
    trained=base.checked()
    inputs=[base.PLAN,base.DECK,base.RESULT,base.ROOT/"partial.json.gz",base.ROOT/"control.json.gz",
            base.prior.DAT,Path(base.__file__),Path(base.prior.__file__)]
    p=dict(inputs={str(f):_hash(f) for f in inputs},cards=trained["cards"],
           rule="No effect labels or donors. Use only relative center displacement on the two-frame agreeing "
                "public ball forecast and live joint state; take a small rate-limited movement and yield when "
                "stock has a robust stroke. All four original controls are repeated; no parameters fitted on their outcomes.")
    if PLAN.exists() and p!=_read(PLAN):
        raise ValueError("Tracking-only comparison changed")
    if not PLAN.exists():
        ROOT.mkdir(parents=True,exist_ok=True)
        _write(PLAN,p)
        _write(DECK,dict(assessment=[r["card"] for r in p["cards"]],cap=base.CAP,protocol=_hash(PLAN)))
    return p


def run():
    p=seal()
    control=base.checked()
    with (patch.object(base,"Partial",Tracking),patch.object(base,"ROOT",ROOT),
          patch.object(base,"DECK",DECK),patch.object(base,"seal",lambda:control)):
        base.run("tracking")
    doc=_read(ROOT/"tracking.json.gz")
    if (doc["cards"]!=[r["card"] for r in p["cards"]] or doc["plan_sha256"]!=_hash(DECK)
        or doc["carry_sha256"]!=_hash(base.prior.earlier.SOURCE) or doc["checkpoint_sha256"]!=_hash(ROOT/"tracking.npz")):
        raise ValueError("Unexpected source or frozen route")
    res=[]
    for row,descriptor in zip(doc["rows"],p["cards"],strict=True):
        r=row["tt323"]
        if r["incoming"]!=descriptor["exact_input"] or not r["same_first"]:
            raise ValueError("Reference physical incoming ball changed")
        res.append(dict(id=descriptor["card"]["id"],paid=r["own_return"],answered=r["answered"],end=r["end"],
                        cue=r["cue"]["tick"] if r["cue"] else None, changed=len(r["changed"]),
                        contact=r["actual_touch"],score=[row["score"]["learner"],row["score"]["opponent"]]))
    _write(ROOT/"results.json",dict(protocol=_hash(PLAN),rows=res))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("seal","play"))
    seal() if p.parse_args().stage=="seal" else run()
