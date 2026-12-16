"""CL343. Isolate lag, drive and matched timing probes in native contact."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import continual_arrival_trials as earlier
from .continual_arrival_trials import actor,base,motor,native,access,LEVELS,digest,_read,_write,half_table

ROOT = Path('artifacts/cl343_contact_phase')
ROLES = ('original','lag','drive','combined','positive','negative')


def paired(x,clock,v,initial,limits):
    stride,lo,hi = limits[:,:5]
    end = round(clock)
    assert 6<=end<=len(x)
    early,late = x[end-6:end-3],x[end-3:end]
    room = np.maximum(0.,.8-np.maximum(abs(early),abs(late)))
    inc = np.clip(.014*v/(np.linalg.norm(v)+1.e-10)/stride,-room,room)
    delta = np.zeros_like(x)
    delta[end-6:end-3] = -inc
    delta[end-3:end] = inc
    # Eliminate any axis whose position stops prevent a matched reference at contact.
    def finish(y):
        r = np.array(initial[:5])
        for u in y[:end]:
            r = np.clip(r+stride*u,lo,hi)
        return r
    ref = finish(x)
    blocked = (abs(finish(x+delta)-ref)>1.e-10)|(abs(finish(x-delta)-ref)>1.e-10)
    delta[:,blocked] = 0.
    return [np.clip(x+sign*delta,-.8,.8) for sign in (1,-1)]


def actions(player,arm,h,sign):
    f,_ = actor.table.forecast(player,h)
    aim,v,clock = actor.request(player,arm,h,f,f,np.zeros(2),'reset',sign)
    def move(lag,gain):
        # Equivalent shift of remaining time in CL308, preserving the command horizon.
        u = actor.movement(player,aim,gain*v,clock+2.-lag if lag!=2 else clock,h['ref'])
        u[min(46,int(np.ceil(clock+2))):] = 0.
        return u
    x = move(2,1.)
    probes = paired(x,clock,v,h['ref'],player.limits)
    return np.stack([x,move(1,1.),move(2,1.35),move(1,1.35),*probes]),clock


def describe(out,face,sign):
    y,ap,m = out['award'],out['approach'],out['pre']
    parts = face.features(ap,m)
    side = half_table.outcome(y[:,0],out['landing'])
    scores = []
    for i in range(len(y)):
        r = dict(hit=bool(ap[i,18]==1),stable=bool(y[i].all()),side=int(side[i]))
        if r['hit']:
            post = out['departure'][i]
            desired = actor.flight.goal(post[5:8],sign,'gravity')-m[i,3:6]
            direction = desired/np.linalg.norm(desired)
            cosine = np.clip(direction@parts['normal'][i],-1.,1.)
            r.update(speed=float(parts['speed'][i]),angle=float(np.rad2deg(np.arccos(cosine))),
                     radial=float(parts['radial'][i]),tick=60*float(ap[i,0]),exit=post[2:5].tolist())
        scores.append(r)
    return scores


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as kine
    from scripts.experimental import tt2161_face_audit as face
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,kine.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(mod.__file__) for mod in (base,actor,actor.table,actor.control,actor.servo,
        actor.flight,actor.table.prior,motor,motor.cam,motor.path,base.source,base.source.job,
        base.source.repeat,native,native.source,native.old,native.advance,native.advance.a,
        half_table,access,t,t.A,long,kine,face))
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    inputs = list(base.source.inputs(files))
    arm,player = kine.Arm(),motor.Motor(False)
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for panel,s,r,_,_ in inputs[slot::4]:
                h = r['h']
                access.relocate(a,s,body,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                for sign in (-1,1):
                    u,clock = actions(player,arm,h,sign)
                    assert abs(u).max()<=.8
                    unique,inv = np.unique(u,axis=0,return_inverse=True)
                    with native.source.surface(a,sim,LEVELS['regular']):
                        out = native.branch(t,long,a,sim,body,s,14,unique)
                    values = describe(out,face,sign)
                    results = [values[i] for i in inv.ravel()]
                    rows.append(dict(panel=panel,launch=r['launch'],sign=sign,h=h,clock=clock,
                                u=u.tolist(),results=results,branches=len(values)+2*int(out['award'][:,0].sum())))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
