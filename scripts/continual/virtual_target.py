"""CL147. Vary the target presented to the direct motor on earned shots."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import wrist_grid_score as grid
from .wrist_grid import batch,base,records,_read,_write,digest

ROOT = Path('artifacts/cl147_virtual_target')
PLAN = ROOT/'PROTOCOL.md'
STEPS = (0,-1,1)
ACTIONS = np.array([[x,y,z,0,0,0] for x in STEPS for y in STEPS for z in STEPS])*[.08,.12,.08,0,0,0]


def motion(F,bank,tick,limits):
    u = np.stack([F.gesture(dict(tick,x=tick['x']+delta),limits,bank,1) for delta in ACTIONS])
    assert u.shape==(27,32,5) and abs(u).max()<=.8
    return u


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2160_deep_contact as view
    from scripts.experimental import tt2054_live_policy as F
    start = process_time()
    stand = base.roll_scale.b.stand
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    for model in (a.model,sim.model):
        base.cap.opening.geometry(model,'stock')
    prior,_,files = grid.load()
    files.update([PLAN,Path(__file__),F.BANK,Path(grid.__file__)])
    files.update(Path(o.__file__) for o in (base,stand,base.replay,long,view,t.A,F,F.Q.K,F.W.M,F.Q.T,F.Q.L))
    with np.load(F.BANK) as f:
        bank = dict(f)
    lookup = {tuple(k):i for i,k in enumerate(prior['index'])}
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for key,p,w,c,latch,first in records(slot,m,long,files):
            if not key[-1]:
                continue
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            u = motion(F,bank,tick,m.limits)
            i = lookup[tuple(key)]
            np.testing.assert_array_equal(u[0],prior['u'][i,0])
            out,pre = base.replay.extended(a,sim,c,latch,u)
            outcome = np.zeros((3,len(u)),bool)
            outcome[0] = out['legal']
            win = outcome[0].copy()
            win[0] = True
            for j,dz in enumerate((-.001,.001),1):
                other,_ = base.replay.extended(a,sim,t.A.shifted(a,c,dz),latch,u[win])
                outcome[j,win] = other['legal']
            np.testing.assert_array_equal(outcome[:,0],prior['outcome'][i,:,0])
            np.testing.assert_array_equal(out['approach'][0],prior['approach'][i,0])
            rows.append(dict(index=key,u=u,approach=out['approach'],outcome=outcome,tested=win,
                             forecast=prior['forecast'][i]))
            if not len(rows)%10:
                print(slot,len(rows),round(process_time()-start,1),flush=True)
    path = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    with patch.object(batch,'ROOT',ROOT):
        batch.batch(run,'trial')
