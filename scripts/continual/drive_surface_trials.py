"""CL295. Hold the arrival constant and grade joint trajectories under physical changes."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np
from . import drive_surface as learner,signal_trials as source,drive_observer as sensor
from .drive_surface import timing,table,CUT
from .joint_trials import native,access,motor,LEVELS,digest,_read,_write

ROOT = Path('artifacts/cl295_drive_surface')
BODIES = ((1.,0),(.80,2))
SURFACES = ('regular','muted')


def run(setting):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2160_deep_contact as view,tt1065_rotary_transfer as kine
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,kine.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(v.__file__) for v in (learner,source,source.job,source.repeat,source.prior,source.prior.session,
       sensor,timing,timing.native,timing.advance,timing.advance.a,table,table.prior,table.control,access,access.stand,
       motor,motor.cam,motor.prior,motor.path,native,native.source,native.old,t,t.A,long,view,kine))
    core = sorted(os.sched_getaffinity(0))[setting]
    os.sched_setaffinity(0,{core})
    data = list(source.inputs(files))
    assert len(data)==len({r['launch'] for _,_,r,_,_ in data})==40
    arm,player = kine.Arm(),motor.Motor(False)
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    np.testing.assert_array_equal(player.limits,body.limits)
    gain,lag = BODIES[setting//2]
    mode = SURFACES[setting%2]
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for panel,s,r,original,tracks in data:
            h = r['h']
            access.relocate(a,s,body,long,np.zeros(3))
            assert not guard.violations(a.data,update=False)
            paths,f,d = learner.options(player,arm,h)
            sent = learner.commands(paths,s['ref'],body.limits)
            delivered = timing.deliver(sent.reshape(16,46,5),lag)
            unique,inv = np.unique(delivered,axis=0,return_inverse=True)
            ix = inv.reshape(4,4)
            with native.source.surface(a,sim,LEVELS[mode]):
                q,approach,y = timing.evaluate(t,long,a,sim,body,s,14,unique,gain)
            if setting==0:
                assert y[ix[0,0],0]==original
            prefix = q[ix,:,:][:,:,:CUT+1]
            np.testing.assert_array_equal(prefix,np.repeat(prefix[:,:1],4,axis=1))
            assert np.isfinite(prefix).all()
            sample = motor.cam.measurement(tracks[mode])
            assert sample is not None and sample[0]>CUT
            hit = approach[:,18]==1
            margin = float((60*approach[hit,0]-sample[0]).min()) if hit.any() else None
            assert margin is None or margin>0,(r['launch'],margin)
            rows.append(dict(panel=panel,launch=r['launch'],h=h,measurement=sample[1].tolist(),margin=margin,
                 q=sensor.encoder(prefix[:,0]).tolist(),u=sent[:,0,:CUT].tolist(),award=y[ix].tolist(),
                 hit=hit[ix].tolist(),branches=len(unique)+2*int(y[:,0].sum())))
            print(setting,len(rows),flush=True)
    a.close()
    stock.close()
    _write(ROOT/f'setting-{setting}.json',dict(rows=rows,limits=body.limits.tolist(),cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
