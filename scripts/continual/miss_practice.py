"""CL271. Can the CL240 practice mechanism demonstrate an original miss?"""
from pathlib import Path
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np
from . import optical_practice as teacher,range_trials as job
from .range_trials import cap,capture,old,motor,advance,_read,_write,digest
from .optical_practice import access,stand,drive

ROOT = Path('artifacts/cl271_miss_practice')
ROLES = ('forecast','later','future')


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2190_speed_envelope as speed
    from scripts.experimental import tt29_partner_fast as physics,tt29_arm_clearance as clearance
    start = process_time()
    ref = job.ROOT/f'trial-{panel}.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',ref,ref.with_suffix('.npz'),motor.BANK,speed.body.MODEL,
             Path('scripts/experimental/tt29_rally_rollout.cpp'),Path(physics.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (teacher,teacher.job,access,access.prior,access.prior.window,
             teacher.aim,teacher.aim.inverse,teacher.aim.inverse.study,job,cap,capture,old,motor,motor.path,
             motor.prior,motor.cam,stand,drive.T,drive.T.u,advance,advance.a,t,t.A,long,speed,speed.body,
             physics,clearance))
    assert all(digest(k)==v for k,v in _read(ref)['pins'].items())
    with np.load(ref.with_suffix('.npz')) as f:
        archived = {k:f[k][f['mode']==0] for k in f.files}
    states = old.cuts(files)
    core = sorted(os.sched_getaffinity(0))[panel]
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    arm = speed.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    sample,tree = access.poses(arm,body.limits,speed)
    flight = physics.NativeBallFlight(a)
    player = motor.Motor(False)
    rows = []
    i = -1
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for idx,(group,_,g) in enumerate(capture.games(files)):
            if group!=panel:
                continue
            for j,p in enumerate(g['points']):
                for k,w in enumerate(p['windows'][1:],1):
                    i += 1
                    if archived['approach'][i,0,18]:
                        continue
                    s = states[idx,j,k]
                    tick,h = cap.index(p,k)
                    lead = w['t']-tick
                    u,src,f = player.choose(h['x'],h['q'],h['ref'])
                    assert (p['card']['id'],k,src)==tuple(archived[z][i] for z in ('launch','leg','source'))
                    np.testing.assert_array_equal(u[:lead+32],archived['commands'][i,0,:lead+32])
                    track = [r['x'] for r in w['pre'][-lead:]+w['ticks']]
                    step,later = motor.cam.measurement(track)
                    initial = np.r_[h['q'][:5],h['ref'][:5]]
                    access.relocate(a,s,body,long,np.zeros(3))
                    assert not guard.violations(a.data,update=False)
                    path = flight.path(a.ball,a.velocity,a.spin,1,bounced=bool(s['received']),horizon=1.1)
                    path = path[(path[:,0]>.05)&(path[:,0]*60<=32+lead)&(path[:,2]>=-1.94)&
                                (path[:,2]<=-1.26)&(path[:,3]>=.788)]
                    def clear(opt):
                        return drive.T.u.static(a,guard,opt[7:12],opt[12:15],opt[15:18])[0]>=-.003
                    def proposals(v):
                        return teacher.plan(speed,arm,sample,tree,body.limits,v,initial,lead,clear)
                    targets = [proposals(f),proposals(later)]
                    with patch.object(teacher,'path',lambda *_:path):
                        targets.append(proposals(None))
                    options = np.stack(targets).reshape(-1,23)
                    ids = np.flatnonzero(np.isfinite(options[:,0]))
                    motions = [u[None,:lead+32]]
                    if len(ids):
                        motions.append(teacher.job.issue(options[ids],arm,lead,initial[5:],body.limits))
                    tapes,inv = np.unique(np.concatenate(motions),axis=0,return_inverse=True)
                    assert abs(tapes).max()<=.8
                    result = job.branch(t,long,a,sim,body,s,lead,tapes)
                    ix = inv.ravel()
                    np.testing.assert_array_equal(result['award'][ix[0]],archived['award'][i,0])
                    np.testing.assert_allclose(result['approach'][ix[0]],archived['approach'][i,0],atol=1.e-9,rtol=0.)
                    y = np.zeros((36,3),bool)
                    y[ids] = result['award'][ix[1:]]
                    approach = np.full((36,19),np.nan)
                    approach[ids] = result['approach'][ix[1:]]
                    rows.append(dict(index=i,launch=p['card']['id'],leg=k,forecast=f,later=later,step=step,
                         unique=len(tapes),branches=len(tapes)+2*int(result['award'][:,0].sum()),
                         target=np.stack(targets),award=y.reshape(3,3,4,3),approach=approach.reshape(3,3,4,19)))
                    print(panel,i,len(ids),y[:,0].sum(),round(process_time()-start,1),flush=True)
    a.close()
    stock.close()
    assert len(rows)==[11,4][panel]
    path = ROOT/f'trial-{panel}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(roles=ROLES,cpu=process_time()-start,
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
