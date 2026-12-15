"""CL171. Replay archived actions with a diagnostic native trace only."""
from functools import lru_cache
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import lift_drive_score as prev
from .drive_trials import advance,cap,test,LEAD,stand,digest,_write

ROOT = Path('artifacts/cl171_pan_authority')
DATA = ROOT/'contact.npz'
instrument = advance.a.instrumented.__wrapped__


@lru_cache(maxsize=2)
def compiled(latch):
    from scripts.experimental import tt1432_long_cut as long
    base = long.C.B.inject
    def capture(src):
        code = base(src)
        step = 'mj_step(model, d);'
        record = 'approach[18] = hit ? 1. : 0.;'
        release = 'observation[8] = contact_radius;'
        assert code.count(step)==code.count(record)==code.count(release)==1
        code = code.replace(step,'''
                    const int panMotor = active[0];
                    const int panJoint = model->actuator_trnid[2 * panMotor];
                    const double panVel = d->qvel[model->jnt_dofadr[panJoint]];
                    const double panPos = d->qpos[model->jnt_qposadr[panJoint]];
                    '''+step)
        # First trace row holds TT2160 velocities. Rows one and two are past
        # at all these contacts and can be repurposed without changing dynamics.
        code = code.replace(record,record+'''
                            if (traces && hit && t>2) {
                                double* obs = traces + static_cast<size_t>(i) * frames * 17 + 17;
                                obs[0] = panVel;
                                obs[1] = panPos;
                                obs[2] = d->ctrl[panMotor];
                                obs[3] = step_control[panMotor] / model->opt.timestep;
                                obs[4] = d->actuator_force[panMotor];
                                obs[5] = model->actuator_forcerange[2*panMotor];
                                obs[6] = model->actuator_forcerange[2*panMotor+1];
                                obs[7] = envelope_no_load;
                                obs[8] = t;
                                obs[9] = tick;
                                obs[10] = micro;
                                obs[11] = drag;
                                obs[12] = lift;
                            }''')
        return code.replace(release,release+'''
                            if (traces && t>2) {
                                double* obs = traces + static_cast<size_t>(i) * frames * 17 + 34;
                                mju_rotVecQuat(obs, d->qvel+vel+3, d->qpos+pos+3);
                            }''')
    with patch.object(long.C.B,'inject',capture):
        return instrument(latch)


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2160_deep_contact as view
    import os
    start = process_time()
    d,b,_,files = prev.study.load(prev.job)
    files.update([ROOT/'PROTOCOL.md',Path(__file__),Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(o.__file__) for o in (long,t,view,advance,advance.a,prev,prev.study,cap,test,stand))
    mask = (b['observation'][:,3]>0)&(b['approach'][:,0,18]==0)&(d['approach'][:,1,18]==1)
    assert mask.sum()==28
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    native = sim.trajectories
    def trace(*args,**kwargs):
        results = native(*args,**kwargs)
        captured.append(kwargs['traces'][:,:3].copy())
        return results
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),
          patch.object(advance.a,'instrumented',compiled),patch.object(sim,'trajectories',trace)):
        for panel,src in enumerate((cap,test)):
            for slot in range(4):
                path = src.ROOT/f'cuts-{slot}.npz'
                files.update([path,path.with_suffix('.json')])
                with np.load(path) as f:
                    s = dict(f)
                for idx in np.flatnonzero(mask&(d['panel']==panel)&np.isin(d['index'],s['i'])):
                    n, = np.flatnonzero(s['i']==d['index'][idx])
                    args = (np.zeros_like(m.actor.gain),s['q'][n],s['prev'][n],s['ref'][n],m.limits[0])
                    c = long.P.cache._Cut(s['state'][n],bool(s['received'][n]),args)
                    pad = b['start_pad'][idx]
                    pick = [1,3]
                    captured = []
                    with patch.object(advance,'LEAD',LEAD-pad):
                        out,pre = advance.extended(a,sim,c,bool(s['latch'][n]),d['u'][idx,pick,pad:])
                    np.testing.assert_array_equal(out['legal'],d['outcome'][idx,pick,0])
                    for k in ('approach','exit'):
                        np.testing.assert_array_equal(out[k],d[k][idx,pick])
                    np.testing.assert_array_equal(pre,d['pre'][idx,pick])
                    obs,spin = captured[0][:,1,:13],captured[0][:,2,:3]
                    np.testing.assert_allclose(obs[:,8]+(obs[:,9]+1)/obs[:,10],60*out['approach'][:,0],atol=1.e-9)
                    assert np.isfinite(spin).all() and np.all(obs[:,7]>0)
                    rows.append(dict(index=idx,obs=obs,spin=spin))
    a.close()
    stock.close()
    rows.sort(key=lambda x:x['index'])
    np.testing.assert_array_equal([r['index'] for r in rows],np.flatnonzero(mask))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
