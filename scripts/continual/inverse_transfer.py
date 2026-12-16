"""CL367. Cross-fit the teacher and separate sensitivity from baseline error."""
from pathlib import Path
from time import process_time
import sys
import os
import numpy as np
from . import departure_inverse as trial
from .departure_inverse import old,source,native,motor,access,LEVELS,_read,_write,digest

ROOT = Path('artifacts/cl367_inverse_transfer')
ROLES = ('base','mean','imitate','separate','known_error','known_map','teacher')


def label(r):
    if not r['options']:
        return None
    values = r['outcomes']
    option = r['options'][0]
    D = np.zeros((10,3))
    for k,(a,b) in enumerate(zip(values[1:11],values[11:21],strict=True)):
        if a['hit'] and b['hit']:
            D[k] = np.subtract(a['exit'],b['exit'])/2
    return np.r_[option['z'],option['want'],(trial.AXES.T@D).ravel()]


def step(want,jac):
    J = np.reshape(jac,(10,3))
    z = want@np.linalg.solve(J.T@J+np.eye(3)*.15**2,J.T)
    return z/max(1.,np.linalg.norm(z)/2.)


def feature(model,arm,h,r,u):
    _,f,q,v,t = old.forecast.request(model,arm,h,r)
    x,vin = old.forecast.at_clock(f,t)
    check = old.actor.movement(model,q,v,t,h['ref'])
    np.testing.assert_array_equal(check,u)
    stride,lo,hi = model.limits[:,:5]
    ref = np.array(h['ref'][:5])
    residual = []
    for i in range(round(t)):
        ref = np.clip(ref+stride*u[i],lo,hi)
        if i+1 in (round(t)-7,round(t)-2):
            residual.extend(ref-q-(i+3-t)*v)
    assert len(residual)==10
    return np.r_[x,vin,q,v,t,(q-h['ref'][:5])/t,residual,r['sign']]


def estimate(x,X,Y):
    # Center all coordinates using training data only.
    scale = np.maximum(X.std(0),.005)
    def gram(a,b):
        a,b = (a-X.mean(0))/scale,(b-X.mean(0))/scale
        distance = ((a[:,None]-b[None])**2).mean(2)
        return np.exp(-.5*distance)+a@b.T/X.shape[1]
    return Y.mean(0)+(gram(x[None],X)@np.linalg.solve(
        gram(X,X)+np.eye(len(X))*.22,Y-Y.mean(0)))[0]


def transfer(pred,mean):
    return [mean[:10],pred[:10],step(pred[10:13],pred[13:])]


def controls(pred,local):
    if local is None:
        return [np.zeros(10)]*3
    return [step(local[10:13],pred[13:]),step(pred[10:13],local[13:]),local[:10]]


def records(slot,files,model,arm):
    for i in range(4):
        # Skip the other half of our evaluation panel.
        if i!=slot and i//2==slot//2:
            continue
        paths = [root/f'case-{i}.json.gz' for root in (trial.ROOT,old.ROOT)]
        files.update(paths)
        d,b = [_read(p) for p in paths]
        assert all(digest(k)==v for k,v in d['pins'].items())
        for sample,r,base in zip(source.cases(i,files),d['rows'],b['rows'],strict=True):
            s,p,cue,j,req,h = sample
            assert (r['id'],r['leg'],r['panel'])==(p['card']['id'],j,i//2)
            u = np.array(base['u'][0])
            x = feature(model,arm,h,req,u)
            yield i,x,label(r),r,u,s,h,req


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,body.MODEL,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (source,old,trial,old.forecast,old.actor,old.actor.servo,motor,native,
          native.source,native.old,native.advance,native.advance.a,old.half_table,access,access.stand,t,t.A,long,body,face))
    model = motor.Motor(False)
    examples = list(records(slot,files,model,body.Arm()))
    training = [(x,y) for i,x,y,*_ in examples if i//2!=slot//2 and y is not None]
    X,Y = map(np.stack,zip(*training))
    train = {r['id'] for i,_,_,r,*_ in examples if i//2!=slot//2}
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,x,y,r,u,s,h,req in examples:
                if i!=slot:
                    continue
                assert r['id'] not in train
                access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                pred = estimate(x,X,Y)
                z = transfer(pred,Y.mean(0))+controls(pred,y)
                issued = trial.apply(u,h['ref'],model.limits,req['clock'],z)
                if y is None:
                    issued[-3:] = u
                commands = np.concatenate((u[None],issued))
                with native.source.surface(a,sim,LEVELS['regular']):
                    out = native.branch(t,long,a,sim,hand,s,14,commands)
                values = old.measure(out,face)
                assert values[0]==r['outcomes'][0] and values[-1]==r['outcomes'][21]
                rows.append(dict(id=r['id'],leg=r['leg'],panel=r['panel'],short=r['short'],sign=r['sign'],
                      outcomes=values,feature=x.tolist(),label=None if y is None else y.tolist(),
                      pred=pred.tolist(),z=np.stack(z).tolist(),branches=len(values)+2*sum(bool(v['side']) for v in values)))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
