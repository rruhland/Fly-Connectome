"""CL236. Separate launch test with a third available torque."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import drive_observer_score as observer,arrival_score as archive
from .drive_switch import native,cap,advance,stand,history,motor,digest,_read,_write
from .drive_observer_score import job

ROOT = Path('artifacts/cl236_drive_transfer')
BODIES = (*job.BODIES,(.8,0),(.8,2))


def load(files):
    b,m,_,r,_,_ = archive.load(files)
    z,_ = history.load(files)
    assert not set(b['launch'][103:])&(set(b['launch'][:103])|set(z['launch']))
    d,_,_,pins = native.old.load()
    files.update(pins)
    return b,m,r,d


def movement(paths,limits,f,initial):
    x,z,t,vx,vy,vz = f
    obs = np.array([x,motor.path.PLANE,z]),np.array([vx,vy,vz]),t
    u,meta = motor.path.predict(paths,obs,initial,limits,'learned')
    return job.commands(u[0],initial[5:],limits),int(meta[0,0])


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2160_deep_contact as view
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (native,job,native.old,native.trial,history,history.trial,archive,
       archive.prior,stand,cap.cap,t,t.A,long,view,advance,advance.a,motor,motor.path))
    b,m,r,d = load(files)
    paths = native.bank(files,motor.Motor())
    states = native.trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for j in range(slot,52,4):
            i = j+103
            s = states[i]
            pad = b['start_pad'][i]
            begin = 14-b['lead'][i]
            prefix = m['u'][i,0,pad:begin]
            n = 46-begin
            ref = b['at_cue'][i,5:]
            records = []
            for factor in (1.,.7,.8):
                if len(prefix):
                    with job.scale(sim,factor):
                        q,_ = native.execute(a,sim,long,body,s,14-pad,m['u'][i,:1,pad:])
                    initial = np.r_[q[0,len(prefix)],ref]
                else:
                    initial = np.r_[s['q'][:5],ref]
                u,k = movement(paths,body.limits,r['frozen'][j],initial)
                if factor==1.:
                    np.testing.assert_allclose(initial,b['at_cue'][i],rtol=0.,atol=1.e-10)
                    np.testing.assert_array_equal(u[0,:n],r['u'][j,5,begin:])
                for lag in (0,2):
                    tapes = job.deliver(u[[0,4,5,6],:n],lag)
                    full = np.concatenate([np.tile(prefix,(4,1,1)),tapes],axis=1)
                    # Capture encoder samples starting exactly at the cue.
                    with job.scale(sim,factor):
                        q,out = native.execute(a,sim,long,body,s,14-pad,full,len(prefix))
                        if not len(prefix):
                            q[:,0] = s['q'][:5]
                        np.testing.assert_array_equal(q[:,0],np.tile(initial[:5],(4,1)))
                        np.testing.assert_array_equal(q[:,:7],np.repeat(q[:1,:7],4,axis=0))
                        assert np.isfinite(q[:,:7]).all()
                        y = np.zeros((4,3),bool)
                        y[:,0] = out['legal']
                        ids = np.flatnonzero(y[:,0])
                        if len(ids):
                            args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
                            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
                            with patch.object(advance,'LEAD',14-pad):
                                for h,dz in enumerate((-.001,.001),1):
                                    cut = t.A.shifted(a,c,dz)
                                    y[ids,h] = advance.extended(a,sim,cut,bool(s['latch']),full[ids])[0]['legal']
                    if factor==1. and not lag:
                        np.testing.assert_array_equal(out['approach'][0],r['approach'][j,5])
                        np.testing.assert_array_equal(y[0],r['outcome'][j,5])
                    records.append(dict(body=BODIES.index((factor,lag)),source=k,q=q[:,:7],outcome=y,
                                        u=u[[0,4,5,6]],initial=initial))
            records.sort(key=lambda x:x['body'])
            rows.append(dict(index=i,**{k:np.stack([e[k] for e in records]) for k in records[0]}))
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,limits=body.limits,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
