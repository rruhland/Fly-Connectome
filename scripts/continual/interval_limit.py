"""CL207. Replay matched interventions and read their public encoder paths."""
from pathlib import Path
import sys
import os
from time import process_time
from unittest.mock import patch
import numpy as np
from . import motion_effect as effect
from .motion_effect import pulse,center,LEAD,digest,_write,_read
from .encoder_trials import advance,stand

ROOT = Path('artifacts/cl207_interval_limit')
DATA = ROOT/'encoders.npz'


def banks(d,files):
    p = effect.archive(pulse,files)
    c = effect.archive(center,files)
    ix = p['index']
    j = np.rint(d['clock'][ix,1]).astype(int)-6
    opts = [0,2,3,4,5,6,7]
    u = np.repeat(d['u'][ix,1:2],len(opts),axis=1)
    for k,h in enumerate(j):
        u[k,:,LEAD+h:LEAD+h+6,1:4] = p['commands'][k,opts]
    a = dict(index=ix,tick=j,u=u,**{key:p[key][:,opts] for key in ('approach','pre','exit','outcome')})
    return a,c


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    d,b,q,_,ref,arm,shift,files = effect.practice.prior.samples()
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(o.__file__) for o in (long,t,t.A,advance,advance.a,pulse,stand,effect))
    memory = pulse.cuts(d,files)
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    native = sim.trajectories

    def capture(*args,**kwargs):
        out = native(*args,**kwargs)
        history.append(kwargs['traces'][:,lead:lead+33,6:11].copy())
        return out

    result = {}
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(sim,'trajectories',capture)):
        for panel,bank in enumerate(banks(d,files)):
            rows = []
            for n,i in enumerate(bank['index']):
                s = memory[i]
                args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
                cut = long.P.cache._Cut(s['state'],bool(s['received']),args)
                pad = b['start_pad'][i]
                lead = LEAD-pad
                history = []
                with patch.object(advance,'LEAD',lead):
                    out,pre = advance.extended(a,sim,cut,bool(s['latch']),bank['u'][n,:,pad:])
                for key in ('approach','exit'):
                    np.testing.assert_array_equal(out[key],bank[key][n])
                np.testing.assert_array_equal(pre,bank['pre'][n])
                np.testing.assert_array_equal(out['legal'],bank['outcome'][n,:,0])
                path, = history
                end = bank['tick'][n]+1
                np.testing.assert_array_equal(path[0,:end],q[i,9 if not panel else -1,:end])
                np.testing.assert_array_equal(path[:,:end],np.broadcast_to(path[:1,:end],path[:,:end].shape))
                rows.append(path)
            result['q'+str(panel)] = np.stack(rows)
    a.close()
    stock.close()
    np.savez_compressed(DATA,**result)
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
