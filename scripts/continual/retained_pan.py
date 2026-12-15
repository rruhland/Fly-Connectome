"""CL164. Supply evaluator-only mixed movement outcomes on the 52 retention probes."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import sys
import os
import numpy as np
from . import drive_trials_score as score
from .drive_trials import stand,advance,windup,arc,LEAD,refresh,test,_read,_write,digest
from .drive_trials_score import pan_drive as pan

ROOT = Path('artifacts/cl164_shadow_errors')
DATA = ROOT/'retention.npz'


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    start = process_time()
    files = {Path(__file__),pan.ROOT/'results.json',ROOT/'PROTOCOL.md',F.BANK}
    files.update(Path(o.__file__) for o in (score,score.trial,pan,stand,advance,windup,arc,test,F,opt,long))
    assert all(digest(k)==v for k,v in _read(pan.ROOT/'results.json')['pins'].items())
    d,b,_,_ = score.load(pan)
    d,b = [{k:v[103:] for k,v in r.items()} for r in (d,b)]
    cuts = []
    for slot in range(4):
        src = test.ROOT/f'cuts-{slot}.npz'
        files.add(src)
        with np.load(src) as f:
            cuts.append(dict(f))
    with np.load(F.BANK) as f:
        bank = dict(f)
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),
          patch.object(advance,'LEAD',LEAD),patch.object(windup,'LEAD',LEAD)):
        for i,k,p in test.points(files):
            assert d['index'][i]==i and d['launch'][i]==p['card']['id']
            s = cuts[i%4]
            n, = np.flatnonzero(s['i']==i)
            args = (np.zeros_like(m.actor.gain),s['q'][n],s['prev'][n],s['ref'][n],m.limits[0])
            c = long.P.cache._Cut(s['state'][n],bool(s['received'][n]),args)
            latch = bool(s['latch'][n])
            w = p['windows'][k]
            f = b['onset'][i]
            reference = b['u'][i,b['fixed'][i]]
            sweep = d['u'][i,1]
            u = np.stack([reference,reference,sweep,sweep])
            state = windup.measure(a,sim,c,latch,u[[0,2]])[1]
            for j,x in enumerate(state):
                u[2*j,LEAD:] = arc.issue(F,opt,bank,w,f,x[:5],x[5:],m.limits)[0][-1]
                u[2*j+1,LEAD:] = refresh(pan,opt,w,f,m.limits,'pan',x[5:])[0]
            frozen = 2*int(d['first'][i])+int(d['last'][i])
            np.testing.assert_allclose(u[[0,3,frozen]],[reference,sweep,d['u'][i,-1]],atol=1.e-10,rtol=0.)
            y = advance.extended(a,sim,c,latch,u)[0]['legal'].astype(bool)
            assert y[0]==b['outcome'][i,b['fixed'][i],0]
            np.testing.assert_array_equal(y[[3,frozen]],d['outcome'][i,[1,-1],0])
            rows.append(y)
    a.close()
    stock.close()
    assert len(rows)==52
    np.savez_compressed(DATA,paid=rows,index=d['index'])
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
