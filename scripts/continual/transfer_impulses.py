"""CL1702. Carry the joint observer from scaled table requests into bounce."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import learned_lift_capacity as lift, joint_phase_score as table
from . import paired_spin_drive as motion
from .learned_lift_capacity import run, fit, films, src, ref

ROOT = Path('artifacts/cl1702_transfer_impulses')
ROLES = ('prior','carry','other','mean','frozen','reset')


def regressor(du,q):
    # Separate transient command history at each settled boundary.
    x,y = table.phase.increments(du,q)
    X = np.zeros((len(x),3,24))
    for k in range(3):
        X[:,k,8*k:8*(k+1)] = x[:,k,:8]
    return X*run.STEP,y*run.STEP


def learn(prior,records):
    # Batch normal equations are equivalent to the recursive rank-one updates.
    w = prior[:24]
    P = prior[24:].reshape(24,24)
    gram = np.linalg.inv(P)
    rhs = gram@w
    for _,du,q in records:
        a,b = regressor(du,q)
        a = a.reshape(-1,24)
        gram += a.T@a
        rhs += a.T@b.ravel()
    return np.r_[np.linalg.solve(gram,rhs),np.linalg.inv(gram).ravel()]


def predict(models,records):
    rows = []
    for _,du,q in records:
        a,b = regressor(du,q)
        err = np.abs(a@models[:,:24].T-b[:,:,None])/run.STEP
        rows.append(np.stack([err[:k].mean((0,1)) for k in (5,table.table.N)]))
    return np.mean(rows,axis=0).T.tolist()


def incoming(p,wrong,game):
    z = run.start(len(ROLES))
    z[1] = learn(z[0],table.study.table_receipts(p,game))
    z[2] = learn(z[0],table.study.table_receipts(wrong,game))
    z[3,:24] = z[1,:24]
    z[4:] = z[1]
    return z


def proposal(model,origin):
    w = model[:24].reshape(3,8)
    trials = []
    for n in lift.cycle.PERIODS:
        x = lift.solve(lift.predict(w,n),n,origin,'public')
        trials.append(dict(n=n,need=lift.cycle.required(n,.62),**x))
    return trials


def select(v):
    return max(v,key=lambda y:y['best']/y['need'])


def score(reader,p,v):
    r = lift.delivered(reader,p,v)
    return dict(n=v['n'],phase=v['phase'],pitch=v['pitch'],expected=v['best']/v['need'],
                **{k:x/v['need'] for k,x in r.items()})


def block(history,arm,play,sim,games):
    g = history[0]['r']['group']
    first = table.condition(history[0],arm,None)
    other = table.condition(history[0],table.OTHER[arm],None)
    challenge = table.study.table_receipts(first,games[2*g+1])
    z = incoming(first,other,games[2*g])
    bank = z.copy()
    rows = []
    before = predict(bank,challenge)
    for e in history:
        r = e['r']
        p = table.condition(e,arm,None)
        np.testing.assert_array_equal(p[31:107],first[31:107])
        x = np.repeat(fit.baseline(e)[None],len(z),axis=0)
        bank[5] = z[5]
        u,q = play(p,e,x,bank)
        # Snapshot uses the incoming response on every read. Discard its updates.
        u[4:5],q[4:5] = play(p,e,x[4:5],z[4:5].copy(),learning='snapshot')
        bank[4] = z[4]
        if r['offer']==0:
            np.testing.assert_array_equal(u[1],u[5])
        fit.motor.check_commands(e,u)
        y = sim(p,u,e['setup'])
        def grade(h,mm=45):
            return run.fit.prev.count(h,e['deadline'],mm)
        n = grade(y)
        floor = np.minimum(n,np.minimum(*[grade(sim(fit.timing.desynchronize(p,t),u,e['setup']))
                                            for t in (-6,6)]))
        a,b,tail = motion.motion(e,q,u)[1:]
        rows.append(dict(seed=r['seed'],offer=r['offer'],level=p[109],group=g,hits=n.tolist(),
                    high=grade(y,50).tolist(),floor=floor.tolist(),turns=a.tolist(),issued=b.tolist(),
                    tail=tail.tolist(),second=y[:,1,:5].tolist(),third=y[:,2,:5].tolist(),
                    changed=(u!=u[:1]).any((1,2)).tolist(),pitch=u[:,:,1:4].astype(int).tolist()))
    after = predict(bank,challenge)
    assert before[4]==after[4]
    return dict(group=g,arm=arm,initial=z[:3,:24].tolist(),before=before,after=after,rows=rows)


def diagnostics(reader,p,block,prior):
    options = [prior]+[proposal(np.array(w),p[111:114]) for w in block['initial'][1:]]
    best = [select(v) for v in options]
    matched = [[q for q in v if q['n']==best[1]['n']][0] for v in options]
    return {k:[score(reader,p,q) for q in qs] for k,qs in [('free',best),('matched',matched)]}


def aggregate(rows):
    data = []
    for role in range(len(ROLES)):
        b = [y for r in rows for y in r['rows']]
        var = {key:np.array([r[key][role] for r in b]) for key in ('hits','high','floor','turns','issued','changed')}
        n = var['hits']
        gains = n-np.array([r['hits'][0] for r in b])
        data.append(dict(role=ROLES[role],first=int(n[::6].sum()),lost=int((-gains).clip(min=0).sum()),
             gain=int(gains.clip(min=0).sum()),missed=sum(int(bool(r['hits'][0]) and not r['hits'][role]) for r in b),
             reached=[int(sum(n>=k)) for k in (1,2,3,4,8)],weak=sum(r['hits'][role] for r in b if r['level']<.7),
             **{k:int(v.sum()) for k,v in var.items()},
             **{k:np.mean([r[k][role] for r in rows],axis=0).tolist() for k in ('before','after')}))
    return data


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),fit.FIT,lift.cycle.PREFIX,lift.SOURCE,table.table.TEST,
            *(Path(m.__file__) for m in (lift,lift.replay,lift.cycle,lift.shape,fit,fit.timing,fit.motor,
             films,motion,table,table.study,table.phase,table.table,table.table.windows,table.table.motor)),
            *run.sources()]
    games,missing = table.table.requests(table.table.TEST)
    assert [len(x) for x in games]==[3,3,5,1,2,2,7,3]
    data = []
    with fit.runtime() as (play,sim),lift.replay.recorder(lift.SOURCE) as reader:
        for h in films.histories(files):
            prior = proposal(run.start(1)[0],h[0]['origin'])
            for arm in table.NOVEL:
                b = block(h,arm,play,sim,games)
                b['lift'] = diagnostics(reader,table.condition(h[0],arm,None),b,prior)
                data.append(b)
            print(len(data),ref.job.cpu(),flush=True)
    report = aggregate(data)
    for b in report:
        print(b['role'],b['first'],b['hits'],b['high'],b['floor'],b['turns'],b['issued'],b['missed'],
              b['reached'][:3],b['before'][1],b['after'][1])
    out = dict(histories=data,stats=report,missing=missing,pins=src.pins(files),cpu=ref.job.cpu())
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
