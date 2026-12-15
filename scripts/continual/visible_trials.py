"""CL298. Grade movement authority at an observable event in each physical condition."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import associated_score as prior,visible_bounce as learner
from .drive_surface_trials import (source,table,access,motor,native,timing,sensor,CUT,LEVELS,
    BODIES,SURFACES,digest,_read,_write)
from .drive_surface import options

ROOT = Path('artifacts/cl298_visible_bounce')


def run(setting):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2160_deep_contact as view,tt1065_rotary_transfer as kine
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,kine.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(v.__file__) for v in (learner,learner.vision,prior,prior.trial,prior.training,prior.learner,
       prior.learner.readout,source,source.job,source.repeat,source.prior,source.prior.session,
       sensor,sensor.dynamics,timing,timing.native,timing.advance,timing.advance.a,table,table.prior,table.control,
       access,access.stand,motor,motor.cam,motor.prior,motor.path,native,native.source,native.old,t,t.A,long,view,kine))
    core = sorted(os.sched_getaffinity(0))[setting]
    os.sched_setaffinity(0,{core})
    data = list(source.inputs(files))
    known = prior.inputs(files)[setting]
    models = prior.training.fit(prior.training.load(files)[0])['full']
    arm,player = kine.Arm(),motor.Motor(False)
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    gain,lag = BODIES[setting//2]
    mode = SURFACES[setting%2]
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for (panel,s,r,original,tracks),entry in zip(data,known,strict=True):
            assert entry['launch']==r['launch']
            access.relocate(a,s,body,long,np.zeros(3))
            assert not guard.violations(a.data,update=False)
            paths,_,_ = options(player,arm,r['h'])
            at = learner.vision.cue(tracks[mode])
            assert at is None or CUT<at<motor.cam.measurement(tracks[mode])[0]
            sent = np.stack([learner.commands(paths,s['ref'],body.limits,b,at) for b in range(2)])
            assert abs(sent).max()<=.8
            delivered = timing.deliver(sent.reshape(-1,46,5),lag)
            unique,inv = np.unique(delivered,axis=0,return_inverse=True)
            ix = inv.reshape(2,3,3)
            with native.source.surface(a,sim,LEVELS[mode]):
                q,approach,y = timing.evaluate(t,long,a,sim,body,s,14,unique,gain)
            prefix = q[ix][:,:,:,:CUT+1]
            np.testing.assert_array_equal(prefix,np.broadcast_to(prefix[0:1,:,0:1],prefix.shape))
            early = sensor.encoder(prefix[0,:,0])
            np.testing.assert_array_equal(early[:2],entry['q'][:2])
            drive = prior.learner.drive(models,early,np.tile(s['ref'][:5],(3,1)),sent[0,:,0,:CUT],body.limits)
            np.testing.assert_array_equal(drive[:2],entry['learned'])
            sel = ix[drive,np.arange(3)]
            for i in range(2):
                np.testing.assert_array_equal(y[sel[i,0]],entry['award'][i][i+2*drive[i]])
            hits = approach[:,18]==1
            margin = float((60*approach[hits,0]-at).min()) if hits.any() and at is not None else None
            assert margin is None or margin>0
            rows.append(dict(panel=panel,launch=r['launch'],time=at,margin=margin,drive=drive.tolist(),
                 q=early.tolist(),u=sent[0,:,0,:CUT].tolist(),award=y[sel].tolist(),hit=hits[sel].tolist(),
                 branches=len(unique)+2*int(y[:,0].sum())))
            print(setting,len(rows),flush=True)
    a.close()
    stock.close()
    _write(ROOT/f'setting-{setting}.json',dict(rows=rows,cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
