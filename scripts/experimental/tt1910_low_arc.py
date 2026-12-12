"""Geometric low returns. Estimate the roll required to cancel pan at wrist pitch."""
from pathlib import Path
import sys
from time import process_time
if __name__ == '__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from scipy.stats import qmc
from . import tt1822_low_swing as S
from .tt4_transfer_trial import _hash,_read,_write
L,D,P = S.L,S.D,S.P
ROOT = Path('artifacts/tt1910_low_arc')


def programs():
    z = qmc.Sobol(8,scramble=True,seed=19101212).random_base2(7)*2-1
    z[0]=0
    return z


def arc(x,ref,limits,coef,z):
    """Use the rotary geometry at impact to decouple roll from pace and pitch."""
    side,height,dt,vx,vy,vz = L.V.flight(x)
    sign = 1 if side<0 else -1
    stride,lo,hi = limits[:,:5]
    z = np.atleast_2d(z)
    wrist = 1.025+np.clip((height-.97)*2,-.15,.10)+z[:,1]*.155
    theta = -lo[1]-lo[2]-wrist
    radius = .396-(wrist-1.)*.16
    pan = np.arcsin(np.clip((abs(side)+.02+.043*z[:,0])/radius,.035,.99))
    yaw = .055-sign*vx*.068+.125*z[:,2]
    roll = np.pi/2-np.arctan2(*coef[-2:,1][::-1])-sign*np.arctan2(
        np.sin(pan-yaw)*np.sin(theta),np.cos(pan-yaw))
    eta = np.clip(60*(dt+(.265-radius*np.cos(pan))/vy),8,26)
    center = np.column_stack([sign*pan,wrist,roll])
    slope = np.column_stack([sign*(.029+.037*z[:,3]),.065*z[:,4],-sign*(.016+.03*z[:,5])])
    lead = np.c_[1.5+2*z[:,6],4+2*z[:,7],1.3+z[:,6]]
    target = np.broadcast_to(ref[:5],(len(z),5)).copy()
    u = np.zeros((len(z),32,5))
    goal = np.broadcast_to(lo,target.shape).copy()
    for j in range(32):
        phase = np.clip(j+1-eta[:,None]+lead,-5,4)
        goal[:,[0,3,4]] = center+phase*slope
        u[:,j] = np.clip((np.clip(goal,lo,hi)-target)/stride,-.8,.8)
        target += u[:,j]*stride
    return u


def experiment(root,bank,stroke):
    start = process_time()
    root.mkdir(exist_ok=True)
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coef = S.B.H.C.S.R.Arm().coef
    records = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for held in [0,1]:
            for r,pt,w,c,latch in L.cases(m,held):
                t = w['ticks'][0]
                u = stroke(t['x'],t['ref'],m.limits,coef,bank)
                out = D.score(a,sim,c,latch,np.concatenate((D.tape(pt,w['t'])[None],u)))
                assert out['legal'][0]==r['paid'] and bool(out['approach'][0,18])==r['touched']
                records.append(dict(held=held,prefix=r['prefix'],x=t['x'],ref=t['ref'],
                               **{k:out[k] for k in ('legal','approach','exit','landing')}))
                print(r['launch'],int(out['legal'].sum()), round(process_time()-start,2),flush=True)
    data = root/'effects.npz'
    np.savez_compressed(data,bank=bank,**{k:np.stack([v[k] for v in records]) for k in records[0]})
    return data


def run():
    root=ROOT
    data=experiment(root,programs(),arc)
    with np.load(data) as d:
        a,b=d['legal'][:18],d['legal'][18:]
        y=np.vstack([a,b])
        best=int(np.argmax(a.sum(0)-((~a)&a[:,:1]).sum(0)))
        stats=dict(best=best,train=int(a[:,best].sum()),later=int(b[:,best].sum()),
            prior=int(y[:,0].sum()),possible=int(y.any(1).sum()),max=int(y.sum(0).max()))
        print(stats)
    sources=[Path(__file__),S.PLAN,L.PLAN,data,L.DATA,L.ROOT/'summary.json',S.B.H.C.S.R.MODEL]
    _write(root/'summary.json',dict(stats=stats,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in sources}))


if __name__=='__main__':
    run()
