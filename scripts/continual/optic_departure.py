"""CL532. Online public velocity prediction and selective observability of outcomes."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import face_center as job
from .face_center import cuts,motor,prior,worker,digest

ROOT = Path('artifacts/cl532_optic_departure')
ROLES = ('mean','cue','instant','body','frozen','cold')


def label(seq):
    out = False
    for i,x in enumerate(seq):
        ok = x is not None and x[1]<0 and x[4]>.5
        if ok and out:
            return i,np.asarray(x[3:])
        out = ok
    return None


def features(model,ref,u,f):
    # The fixed queue emits zero rates after its last entry. Three source forecasts extend past it.
    if round(f[2]*60)>len(u):
        u = np.pad(u,((0,round(f[2]*60)+6-len(u)),(0,0)))
    gap,k,q,_ = model.geometry(ref,u,f)
    refs = [ref]
    for v in u[:k]:
        refs.append(np.clip(refs[-1]+model.stride*v,model.lo,model.hi))
    def encode(angles):
        pose = model.arm.pose(angles)
        n = pose[-1,3:]*np.sign(pose[-1,4])
        speed = (pose[-1,:3]-pose[0,:3])*60
        inc = f[3:6]-[0,0,9.81*(k/60-f[2])]
        impulse = n*((speed-inc)@n)
        delta = [f[0],prior.cam.PLANE,f[1]]+(k/60-f[2])*f[3:6]-pose[-1,:3]-model.shift
        return np.r_[cue,n*3,speed,impulse,(delta-n*(delta@n))/.05]
    cue = np.r_[1.,f[:2]*2,f[2]*4,f[3:6]]
    return {'mean':np.ones(1),'cue':cue,'body':encode(q),'instant':encode(np.array(refs[-2:]))}


class Predictor:
    def __init__(self,dim):
        self.g = np.eye(dim)
        self.b = np.zeros((dim,3))

    def write(self,x,y):
        self.g += np.outer(x,x)
        self.b += np.outer(x,y)

    def read(self,x):
        return x@np.linalg.solve(self.g,self.b)


def collect(files,model,train,source):
    path = (job.SOURCES+[cuts.live.ROOT/'online/live-0.json.gz'])[source]
    files.add(path)
    observer = motor.Motor(False).observer
    for i,g in enumerate(worker._read(path)['games']):
        obs = [o for p in g['points'] for o in p['obs']]
        actions = [a for p in g['points'] for a in p['actions']]
        for j,r in enumerate(g['requests']):
            t = r['tick']
            if source==3:
                p, = g['points']
                u = cuts.command(train,p,t,r)
                f = np.array(r['choice']['f'])
                rev = r['revision']
                if rev['changed']:
                    f += rev['weight']*rev['gain']*np.array(rev['delta'])
            else:
                f = observer.predict(*motor.cam.features(obs[t][1]))
                assert 60*f[2]==r['clock']
                sign = (r['sign'],0,-r['sign'])[source] if not j else r['sign']
                u = prior.motor.recall(*train,np.r_[f,sign],'small')
                n = min(len(u),len(actions)-t,r.get('recovery',t+46)-t)
                np.testing.assert_allclose(u[:n],np.array(actions[t:t+n])[:,:5],atol=1.e-10,rtol=0.)
            x = features(model,np.array(obs[t][3][:5]),u,f)
            observation = label([o[1] for o in obs[t+5:t+60]])
            yield dict(game=i,leg=j,launch=g['points'][0]['card']['id'],won=j<g['returns']),x,observation


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(motor.cam.__file__)}
    start = process_time()
    model = job.Face(files)
    train = worker.training(files)
    cases = [c for i in range(3) for c in collect(files,model,train,i)]
    earlier = {r['launch'] for r,_,_ in cases}
    shape = cases[0][1]
    key = lambda k:'body' if k in ('cold','frozen') else k
    learners = {k:Predictor(len(shape[key(k)])) for k in ROLES}
    def update(x,y,history):
        for k,p in learners.items():
            if k!=('cold' if history else 'frozen'):
                p.write(x[key(k)],y)
    def retention():
        return float(np.mean([np.linalg.norm(learners['body'].read(x['body'])-obs[1])
                              for _,x,obs in cases if obs is not None]))
    for _,x,obs in cases:
        if obs is not None:
            update(x,obs[1],True)
    before = retention()
    rows = []
    for meta,x,obs in collect(files,model,train,3):
        assert meta['launch'] not in earlier
        pred = {k:p.read(x[key(k)]) for k,p in learners.items()}
        if obs is not None:
            j,y = obs
            meta.update(offset=j+5,error={k:float(np.linalg.norm(v-y)) for k,v in pred.items()})
            update(x,y,False)
        rows.append(meta)
    assert len(rows)==93 and sum(r['won'] for r in rows)==69
    after = retention()
    summary = {}
    for name,group in [('all',rows),('opening',[r for r in rows if not r['leg']]),('later',[r for r in rows if r['leg']]),
              ('fault',[r for r in rows if not r['won']]),('early',[r for r in rows if r['game']<12]),
              ('late',[r for r in rows if r['game']>=12])]:
        errors = [r['error'] for r in group if 'error' in r]
        summary[name] = dict(n=len(group),seen=len(errors),**{k:float(np.mean([e[k] for e in errors])) for k in ROLES})
        print(name,np.round(list(summary[name].values()),3))
    full = summary['all']
    halves = [summary[k] for k in ('early','late')]
    passed = (full['body']<=.85*min(full['cue'],full['mean']) and summary['fault']['seen']>=12
              and all(r['body']<r['instant'] for r in halves))
    learning = after<=before and all(r['body']<r['frozen'] for r in halves)
    output = dict(summary=summary,rows=rows,original=[before,after],passed=passed,learning=learning,
       train=[len(cases),sum(c[2] is not None for c in cases)],cpu=process_time()-start,
       pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    print(passed,learning,before,after,output['cpu'])
    worker._write(ROOT/'results.json',output)


if __name__=='__main__':
    report()
