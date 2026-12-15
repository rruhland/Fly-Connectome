"""CL245. Practice wrist contrasts on the original mount, test on changed mounts."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import pose_recall_score as base, blade_rotation, half_table
from .pose_recall_trials import native, cap, access, prior, learner, advance, digest, _read, _write

ROOT = Path('artifacts/cl245_tool_contrast')
STEP = .16
SHIFTS = (0,-1,1)
METRIC = learner.ROLES.index('metric')


def plans(bank, f, initial, n, shifts=SHIFTS):
    j,goal,tick = learner.retrieve(bank,f,initial,'metric')
    u = np.stack([learner.motion(goal+STEP*h*np.eye(5)[4],bank['rate'][j],tick,
                       initial[5:],bank['limits'],n) for h in shifts])
    assert abs(u).max()<=.80000001
    return u,j


def grade(t,long,a,body,sim,guard,s,lead,u,stress):
    access.relocate(a,s,body,long,np.zeros(3))
    valid = not guard.violations(a.data,update=False)
    y = np.zeros((len(u),3),bool)
    sides = np.zeros(len(u),int)
    approach = np.full((len(u),19),np.nan)
    if valid:
        args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
        c = long.P.cache._Cut(s['state'],bool(s['received']),args)
        with patch.object(advance,'LEAD',lead):
            out,_ = advance.extended(a,sim,c,bool(s['latch']),u)
            y[:,0] = out['legal']
            approach = out['approach']
            sides = half_table.outcome(y[:,0],out['landing'])
            ok = y[:,0]
            if stress and ok.any():
                for j,dz in enumerate((-.001,.001),1):
                    cut = t.A.shifted(a,c,dz)
                    alt,_ = advance.extended(a,sim,cut,bool(s['latch']),u[ok])
                    y[ok,j] = alt['legal']
    return dict(valid=valid,award=sides,outcome=y,approach=approach,
                branches=int(valid)*len(u)+2*int(stress)*int(y[:,0].sum()))


def setup(t,core,step,files):
    from scripts.experimental import tt19_so101 as physical,tt29_arm_clearance as clear
    files.update(Path(mod.__file__) for mod in (physical,clear))
    angle = STEP*step
    with patch.object(physical,'_BLADE_TWIST',physical._BLADE_TWIST+angle):
        a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    settings = blade_rotation.check_model(a.model,angle)
    assert settings==blade_rotation.check_model(sim.model,angle)
    np.testing.assert_allclose(a.model.geom('learner_racket').pos,[0.,0.,-.092])
    return a,body,sim,stock,guard,settings


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path('scripts/experimental/tt29_rally_rollout.cpp'),
             base.ROOT/'results.json',prior.job.motor.BANK}
    files.update(Path(o.__file__) for o in (base,base.job,prior.job,prior.job.prior,native,native.trial,
                 native.practice,cap.cap,t,t.A,long,access,access.stand,learner,advance,advance.a,
                 blade_rotation,half_table,prior.job.motor,prior.job.motor.cam))
    b,d,bank,_,_ = base.load(files)
    _,m,r,cuts = prior.job.prior.load(files)
    f = prior.job.forecasts(files,b,m,r)
    states = native.trial.cuts(cuts,files)
    train = slot==3
    step = 0 if train else SHIFTS[slot]
    a,body,sim,stock,guard,settings = setup(t,core,step,files)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in (range(103) if train else range(103,len(f))):
            s = states[i]
            pad,begin = b['start_pad'][i],14-b['lead'][i]
            if train:
                exclude = b['launch'][bank['source']]==b['launch'][i]
                chosen = dict(bank,won=bank['won']&~exclude)
                cmd,k = plans(chosen,f[i],b['at_cue'][i],46-begin,(*SHIFTS,-2,2))
                assert not exclude[k]
                prefix = m['u'][i,0]
            else:
                cmd,k = plans(bank,f[i],b['at_cue'][i],46-begin)
                prefix = d['u'][i-103,1+METRIC]
                np.testing.assert_array_equal(cmd[0],prefix[begin:])
                assert k==d['ids'][i-103,METRIC]
            u = np.tile(prefix[pad:],(len(cmd),1,1))
            u[:,begin-pad:] = cmd
            out = grade(t,long,a,body,sim,guard,s,14-pad,u,not train)
            if not step and not train:
                np.testing.assert_array_equal(out['outcome'][0],d['outcome'][i-103,1+METRIC])
                np.testing.assert_array_equal(out['approach'][0],d['approach'][i-103,1+METRIC])
            rows.append(dict(index=i,launch=b['launch'][i],group=b['group'][i],source=k,
                        forecast=f[i],u=np.pad(u,((0,0),(pad,0),(0,0))),**out))
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,step=step,settings=settings,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(rows),sum(r['valid'] for r in rows),round(process_time()-start,2),flush=True)


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
