"""CL1851. Independent movement for all comparisons, no future reads to actor."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import arm_kernel_action
from . import body_tracking as task, ready_posterior_score as source
from .ready_posterior_score import prior,sim,action,LIB,measured

ROOT = Path('artifacts/cl1851_body_tracking')
ROLES = ('bare','full','erase','single','last','frozen','fixed','narrow','random')


def advance(law,a,q,v,g):
    desired = a[np.arange(len(a))[:,None],np.arange(3),law['lag'][None,:]]
    goal = desired*law['gain']
    g = np.clip(g,goal-law['slack'],goal+law['slack'])
    for _ in range(8):
        v += (law['omega']**2*(g-q)-2*law['decay']*law['omega']*v)/8.
        v = np.clip(v,-law['speed'],law['speed'])
        q += v/8.
    return q,v,g


def metrics(u):
    speed = np.sqrt(np.mean((u*u).sum(-1),axis=0))
    jerk = np.sqrt(np.mean((np.diff(u,n=2,axis=0)**2).sum(-1),axis=0))*900
    turns = []
    for tape in u.transpose(1,0,2):
        total = 0
        for x in tape.T:
            active = np.flatnonzero(abs(x)>3./30./prior.old.STEP)
            t = active[1:][np.diff(np.sign(x[active]))!=0]
            total += int((np.diff(t)<=3).sum())
        turns.append(total)
    return dict(speed=speed*30*prior.old.STEP,jerk=jerk/np.maximum(speed,1.e-10),turns=turns)


def play(actors,law,cmd,prep,goal):
    pre = sim.test_motion(law,prep)[1:]
    for actor in actors:
        actor.reset((prep,pre))
    n = len(actors)
    a = np.zeros((n,3,4))
    q,v,g = np.zeros((3,n,3))
    enc = [q.copy()]
    out,actual = [],[q.copy()]
    for request in cmd:
        du = np.stack([m.act(x,request) for m,x in zip(actors,enc[-1],strict=True)])
        a[:,:,1:] = a[:,:,:-1].copy()
        a[:,:,0] += du
        q,v,g = advance(law,a,q,v,g)
        enc.append(np.floor(q+.5))
        actual.append(q.copy())
        out.append(du)
    for actor,p in zip(actors,enc[-1],strict=True):
        actor.end(p)
    u,y = np.stack(out),np.stack(enc)
    # Reference holds can begin with an infeasible instantaneous halt.
    pos = prev = np.zeros(3)
    for rate,step in zip(cmd,u[:,0],strict=True):
        prev = sim.table.motor.bounded(rate,pos,prev,np.zeros(3),4)
        np.testing.assert_array_equal(prev,step)
        pos = pos+prev
    assert np.max(abs(u))<=8 and np.max(abs(u.cumsum(0)))<=34
    assert np.max(abs(np.diff(u,axis=0,prepend=np.zeros((1,n,3)))))<=4
    for j in range(n):
        np.testing.assert_array_equal(sim.test_motion(law,u[:,j]),y[:,j])
    target = np.einsum('tij,ij->ti',sim.model.window(cmd),goal).cumsum(0)
    error = np.abs(y[1:]-target[:,None]).mean(-1)
    actual = np.stack(actual)
    return dict(u=u,q=y,request=cmd,target=target,actual=actual,issued=metrics(u),real=metrics(np.diff(actual,axis=0)),
                early=error[:5].mean(0),full=error.mean(0),end=error[-1],
                tail=abs(actual[-5:]-actual[-1]).max(axis=(0,2)))


def run(files):
    data = json.loads(gzip.decompress(LIB.read_bytes()))
    models = {k:np.asarray(v) for k,v in data['models'].items()}
    goal = models['narrow'].mean(0)
    rng = np.random.default_rng(1851000)
    _,held = sim.requests()
    preparations = [measured(action.read('varied',i,files))[0] for i in range(24)]
    rows = []
    for h in range(24):
        actors = [task.Tracker(models[k] if k in ('narrow','random') else models['broad'],goal,k)
                  for k in ROLES]
        a,b = sim.hidden(rng,h%2),sim.hidden(rng,1-h%2)
        indices = iter(rng.choice(len(held),3,replace=False))
        for j,law in enumerate((a,a,b,b,a,a)):
            i = int(rng.integers(len(preparations)))
            key,u = held[next(indices)] if j in (0,3,4) else ('other',sim.random_path(rng))
            rows.append(dict(h=h,j=j,key=key,prep=i,**play(actors,law,u,preparations[i],goal)))
    return rows


def summarize(rows):
    out = {}
    for part,indices in dict(first=[0],switch=[2],back=[4],repeat=[1,3,5],all=list(range(6))).items():
        keep = [r for r in rows if r['j'] in indices]
        errors = np.array([r['full'] for r in keep]).reshape(24,len(indices),len(ROLES)).mean(1)
        delta = errors-errors[:,1:2]
        info = dict(omit=(delta.sum(0)-delta.max(0))/23,wins=(delta>1.e-9).sum(0),
                    losses=(delta< -1.e-9).sum(0))
        for k in ('early','full','end','tail'):
            info[k] = np.mean([r[k] for r in keep],0)
        for label in ('issued','real'):
            for k in ('speed','jerk','turns'):
                reduce = np.sum if k=='turns' else np.mean
                info[label+'_'+k] = reduce([r[label][k] for r in keep],0)
        out[part] = info
    return out


def main():
    files = [LIB,ROOT/'PROTOCOL.md',ROOT/'HOLD.md',Path(__file__),*(Path(v.__file__) for v in
             (task,source,source.films,arm_kernel_action,sim,prior,sim.table,sim.table.motor,
              sim.table.windows,sim.model,task.prior,task.shape)),sim.table.DONOR]
    rows = run(files)
    stats = summarize(rows)
    print(ROLES)
    for k,o in stats.items():
        print(k,np.round(o['full'],3),o['real_turns'],np.round(o['real_jerk'],1),flush=True)
    prior.write(ROOT/'results.json.gz',dict(cpu=process_time(),pins=prior.util.pins(files),
                                             roles=ROLES,rows=rows,stats=stats))


if __name__=='__main__':
    main()
