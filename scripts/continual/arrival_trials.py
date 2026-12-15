"""CL223. Test the public clock while holding the motion generator fixed."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import path_trials as job,arrival_clock as vision
from .path_trials import p,old,cap,trial,advance,stand,LEAD,digest,_read,_write

ROOT = Path('artifacts/cl223_arrival_clock')
ROLES = ('physics','clock','online','frozen','second','third','fourth')


def records(b,m,files):
    from scripts.experimental import tt1730_approach_history as opt
    files.add(Path(opt.__file__))
    rows = []
    for src in (trial.cap,trial.test):
        for idx,k,pt in src.points(files):
            i = len(rows)
            assert b['launch'][i]==pt['card']['id'] and b['leg'][i]==k
            w = pt['windows'][k]
            start = LEAD-b['lead'][i]
            track = [h['x'] for h in w['pre'][start:]+w['ticks']]
            np.testing.assert_array_equal(opt.flight(track[0]),b['cue'][i])
            f,key = vision.features(track[0])
            pair = vision.measurement(track)
            tick,y = (-1,None) if pair is None else pair
            assert not m['approach'][i,0,18] or tick<=60*job.contact(b,m,i,0)[2]+1.e-8
            rows.append((f,key,tick,y))
    assert len(rows)==155
    return rows


def forecasts(b,m,files):
    rows = records(b,m,files)
    models = {k:vision.Memory() for k in ('eight','some','frozen','wins','faults')}
    models['bias'] = vision.Memory(1)
    for i,(f,key,t,y) in enumerate(rows[:103]):
        if y is None:
            continue
        for role,model in models.items():
            if ((role=='eight' and i>=8) or (role=='some' and i>=32)
                or (role=='wins' and not m['outcome'][i,0,0]) or (role=='faults' and m['outcome'][i,0,0])):
                continue
            model.observe(f,key,y)
    from copy import deepcopy
    result = []
    for g in (0,1):
        online = deepcopy(models['frozen'])
        recent = np.zeros(6)
        for i in np.flatnonzero((np.arange(len(rows))>=103)&(b['group']==g)):
            f,key,t,y = rows[i]
            z = {k:v.predict(f,key) for k,v in models.items()}
            clock = f.copy()
            clock[2] = z['frozen'][2]
            z.update(physics=f,clock=clock,online=online.predict(f,key),recent=f+recent)
            result.append(dict(index=i,tick=t,**z))
            if y is not None:
                online.observe(f,key,y)
                recent = y-f
    return {z['index']:z for z in result},{k:v.n for k,v in models.items()}


def plans(b,m,i,bank,limits,z):
    early = m['u'][i,0,:LEAD-b['lead'][i]]
    commands = [m['u'][i,[0,11]]]
    for role in ROLES[:4]:
        x,h,t,vx,vy,vz = z[role]
        obs = np.array([x,vision.PLANE,h]),np.array([vx,vy,vz]),t
        u,_ = p.predict(bank,obs,b['at_cue'][i],limits,'learned')
        if role!='frozen':
            u = u[:1]
        commands.append(np.concatenate([np.broadcast_to(early,(len(u),*early.shape)),u[:,:46-len(early)]],axis=1))
    return np.concatenate(commands)


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    start = process_time()
    d,b,m,files = old.load()
    files.update([body.MODEL,Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(j.__file__) for j in (t,t.A,long,body,p,old,old.capture,job,stand,advance,advance.a,trial,cap.cap,vision))
    predictions,counts = forecasts(b,m,files)
    states = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,motor,sim,stock = stand.setup(t)
    arm = body.Arm()
    bank = job.practice(b,m,arm,motor.limits)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in np.flatnonzero(d['panel']==1)[slot::4]:
            z = predictions[i]
            u = plans(b,m,i,bank,motor.limits,z)
            assert abs(u).max()<=.80000001
            response = job.execute(t,long,a,sim,motor,states[i],b['start_pad'][i],u)
            for k in ('approach','outcome'):
                np.testing.assert_array_equal(response[k][:2],m[k][i,[0,11]])
            a0 = response['approach'][4]
            assert not a0[18] or z['tick']<=60*a0[0]-.125-LEAD+b['start_pad'][i]+b['lead'][i]+1.e-8
            rows.append(dict(u=u,**response,**z))
    a.close()
    stock.close()
    data = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(data,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(data)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,counts=counts,
        pins={str(Path(f).resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
