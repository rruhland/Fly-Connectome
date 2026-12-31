"""CL2020. Offline intervention practice on single posture-to-pitch associations."""
import os
from time import process_time
import numpy as np
from . import joint_reserve_fit as fit
from .joint_reserve_fit import ROOT, motor, prior


BANK = ROOT/"credit.npz"
SEED = 202020


def candidates():
    # Both signs at each measured neighborhood. Reference first.
    eye = np.eye(motor.DIM)*5.
    return np.vstack([np.zeros(motor.DIM),eye,-eye])


def practice():
    if BANK.exists():
        raise FileExistsError(BANK)
    t0 = process_time()
    pool = prior.work.pool("practice",SEED,steps=36)
    with np.load(fit.FIT) as d:
        centers = d["centers"]
    ids = np.flatnonzero(motor.amplitude(pool.state)>.20)
    # Use three fresh practice repetitions per earlier observation.
    assert np.all(ids.reshape(-1,5)%5==np.arange(5))
    ids = ids.reshape(-1,5)[:,:3].ravel()
    actions = candidates()
    partial = ROOT/"credit-partial.npz"
    previous,saved = 0.,[]
    if partial.exists():
        with np.load(partial) as d:
            previous = float(d["cpu"])
            saved = d["scores"].tolist()
            np.testing.assert_array_equal(ids,d["ids"])
    for k in range(len(saved),len(actions)):
        score = np.concatenate([fit.play(pool.take(ix),centers,actions[k])
                                for ix in np.array_split(ids,3)])
        saved.append(score.tolist())
        if k%4==0 or k+1==len(actions):
            cpu = previous+process_time()-t0
            print(k,len(ids),int(score[:,0].sum()),int((score[:,0]>=2).sum()),round(cpu,2),flush=True)
            tmp = ROOT/"pending.npz"
            np.savez_compressed(tmp,ids=ids,actions=actions,centers=centers,scores=saved,cpu=cpu)
            os.replace(tmp,partial)
    os.replace(partial,BANK)


if __name__=="__main__":
    practice()
