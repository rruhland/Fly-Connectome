"""Measure direct output errors at held expert states before closed-loop drift."""
import numpy as np

from . import tt483_local_servo as study
from .tt4_transfer_trial import _read, _write, _hash


def compare():
    results=[]
    stride=study.court.fit.stride()
    for index in (4,10):
        src=study.source.ROOT/"teacher"/f"{index:03d}.json.gz"
        run=_read(src)
        tape=run["record"]["public_demonstration"]
        contacts=np.array([e["step"] for e in run["record"]["events"] if e["kind"]=="contact" and e["side"]==1])
        t=np.arange(len(tape))
        after=np.searchsorted(contacts,t+1)
        distance=np.full(len(t),len(t)+1)
        valid=after<len(contacts)
        distance[valid]=contacts[after[valid]]-t[valid]
        for role in ("early","carried"):
            pupil=study.Player(study.ROOT/f"{role}.npz")
            issued=np.array([r["u"][:5] for r in tape])
            guessed=np.array([pupil.command(r["x"],np.array(r["q"]),np.array(r["ref"]),stride,None,None)[:5] for r in tape])
            cuts={}
            for name,take in (("final_10_ticks",distance<=10),("earlier_11_28",(distance>10)&(distance<=28)),
                              ("other",distance>28)):
                a,b=issued[take],guessed[take]
                moving=abs(a)>.20
                cuts[name]=dict(clocks=int(take.sum()),rms=float(np.mean((a-b)**2)**.5),
                                rms_by_joint=np.sqrt(np.mean((a-b)**2,axis=0)).tolist(),
                                issued_active_joint_clocks=int(moving.sum()),
                                opposite_fraction=float(np.mean((a*b)[moving]<0.)))
            results.append(dict(teacher_id=run["id"],role=role,source=_hash(src),phases=cuts))
    _write(study.ROOT/"held-command-errors.json",results)


if __name__=="__main__":
    compare()
