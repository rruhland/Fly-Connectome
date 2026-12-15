"""CL202. Reissue command histories to recover encoder readings for self-supervision."""
import os
import sys
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from .repeat_contact import impact,trial,stand,advance,LEAD,digest,_read,_write
from . import signed_gap

ROOT = Path('artifacts/cl202_center_memory')
DATA = ROOT/'encoders.npz'


def load():
    d,b,m,files = impact.load()
    return d,b,{k:np.concatenate([m[k],d[k][:,-1:]],axis=1) for k in m},files


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt1730_approach_history as opt,tt1065_rotary_transfer as body
    start = process_time()
    d,b,m,files = load()
    calib = signed_gap.optical.pass_check.stereo.ROOT/'results.json'
    shift = np.array(_read(calib)['observations'][0])
    arm = body.Arm()
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp'),calib,body.MODEL])
    files.update(Path(o.__file__) for o in (long,t,t.A,advance,advance.a,trial,stand,opt,body,trial.cap,trial.test))
    memory = trial.cuts(d,files)
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,model,sim,stock = stand.setup(t)
    rows = []
    native = sim.trajectories

    def capture(*args,**kwargs):
        out = native(*args,**kwargs)
        history.append(kwargs['traces'][:,lead:lead+33,6:11].copy())
        return out

    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(sim,'trajectories',capture)):
        for panel,src in enumerate((trial.cap,trial.test)):
            for idx,k,p in src.points(files):
                i = len(rows)
                assert idx==d['index'][i] and k==d['leg'][i] and p['card']['id']==d['launch'][i]
                w = p['windows'][k]
                tick = w['ticks'][6]['x'] if len(w['ticks'])>6 else None
                j = 6 if tick is not None and tick[4]<-.85 else 0
                f = opt.flight(w['ticks'][j]['x'])
                s = memory[i]
                args = (np.zeros_like(model.actor.gain),s['q'],s['prev'],s['ref'],model.limits[0])
                c = long.P.cache._Cut(s['state'],bool(s['received']),args)
                pad = b['start_pad'][i]
                lead = LEAD-pad
                history = []
                with patch.object(advance,'LEAD',lead):
                    out,_ = advance.extended(a,sim,c,bool(s['latch']),m['u'][i,:,pad:])
                np.testing.assert_array_equal(out['approach'],m['approach'][i])
                np.testing.assert_array_equal(out['legal'],m['outcome'][i,:,0])
                hit = out['approach'][:,18]==1
                assert (60*out['approach'][hit,0]-.125>=lead+j).all()
                q, = history
                np.testing.assert_allclose(q[0,0],b['state'][i,0,:5],rtol=0.,atol=1.e-9)
                pose = arm.pose(q.reshape(-1,5)).reshape(*q.shape[:2],6)
                pose[...,:3] += shift
                rows.append(dict(q=q,pose=pose,forecast=f,tick=j))
    a.close()
    stock.close()
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
