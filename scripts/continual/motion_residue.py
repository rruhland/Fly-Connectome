"""CL782. Predict the part of upcoming joint motion unexplained by issued actions."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import feedback_control as study, motion_recall, real_envelope as real

ROOT=Path('artifacts/cl782_motion_residue')
TICK=real.STEP
W=np.array([a['w'] for a in json.loads(Path('artifacts/cl770_response_population/prior.json').read_text())])
METHODS=('recall','linear')
BASE=('unchanged','cancel')
ARMS=('carry','reset','snapshot','mismatch')


class Archive:
    """Use the raw prefix to construct a query before any subsequent receipt."""
    def __init__(self,memory):
        self.x=[np.array(x) for x in memory.get('x',[])]
        self.y=[np.array(y) for y in memory.get('y',[])]

    def save(self):
        return dict(x=np.asarray(self.x).tolist(),y=np.asarray(self.y).tolist())

    def update(self,key,value):
        self.x.append(key)
        self.y.append(value)

    def predict(self,x):
        if not self.x:
            return {k:np.zeros(3) for k in METHODS}
        keys=np.array(self.x)
        values=np.array(self.y)
        # Reversal symmetry for the nearest examples. Linear fit is odd already.
        match=keys@x
        sign=np.where(match>=0,1.,-1.)
        dist=np.sum(keys**2,axis=1)+x@x-2*abs(match)
        i=np.argsort(dist,kind='stable')[:8]
        weights=np.exp(-.5*dist[i])
        recall=(weights*sign[i])@values[i]/(1.+weights.sum())
        linear=x@np.linalg.solve(keys.T@keys+np.eye(len(x)),keys.T@values)
        return dict(recall=recall,linear=linear)


def replay(rows,arm,memory=None,index=0):
    model=Archive(memory if memory and arm!='reset' else {})
    learn=arm!='snapshot' or index<2
    commands=np.zeros_like(W)
    last=sent=np.zeros(3)
    history=np.zeros((3,3))
    active=False
    results=[]
    for j,r in enumerate(rows):
        q=np.array(r['q'])
        error=(q-last-(commands*W).sum(axis=1))/TICK
        if active:
            history[1:]=history[:-1].copy()
            history[0]=error
            if learn and len(results)>=2:
                y=history[0]+history[1]
                model.update(results[-2]['x'],np.roll(y,-1) if arm=='mismatch' else y)
            x=history.flatten()
            pred=model.predict(x)
            # Predicted motion for a hold starting now. The current command
            # has not been consumed, so this cannot see any later change.
            hold=(commands[:,:-1]*W[:,1:]).sum(axis=1)+(commands[:,:-2]*W[:,2:]).sum(axis=1)
            results.append(dict(j=j,x=x,error=error,hold=hold,pred=dict(pred,unchanged=np.zeros(3),cancel=-error)))
        u=np.array(r['u'])
        commands[:,1:]=commands[:,:-1].copy()
        commands[:,0]=u-sent
        active=active or bool(np.any(u))
        sent,last=u,q
    return results,model.save()


def score(rows,results,method,detail=False):
    if len(results)<3:
        return dict(mae=None,vertical=None,n=0,held=None,nh=0,early=None)
    residual=np.array([r['error'] for r in results])
    error=(residual[1:-1]+residual[2:]-np.array([r['pred'][method] for r in results[:-2]]))*TICK
    starts=np.array([r['j'] for r in results[:-2]])
    u,q=(np.array([r[k] for r in rows]) for k in ['u','q'])
    holds=((u[starts-1]==u[starts])&(u[starts]==u[starts+1])).all(axis=1)
    predicted=np.array([r['hold']+r['pred'][method]*TICK for r in results[:-2]])
    actual=q[starts+2]-q[starts]
    assert np.allclose(actual[holds]-predicted[holds],error[holds],atol=1e-10)
    def mae(v):
        return float(abs(v).mean()) if len(v) else None
    item=dict(mae=mae(error),vertical=mae(error@motion_recall.room.LEVER*1000),
              n=len(starts),held=mae(error[holds]),nh=int(holds.sum()),early=mae(error[:6]))
    if detail:
        ms=np.array([r['ms'] for r in rows])
        tail=np.flatnonzero(np.any(np.diff(u,axis=0),axis=1))[-1]+1
        v=np.diff(q[:,0])/np.diff(ms)*1000
        idx=np.where((np.arange(len(v))>=tail)&(abs(v)>3))[0]
        turns=idx[1:][v[idx[1:]]*v[idx[:-1]]<0]
        # Two-read prediction ending on the reversal. Only the two-read
        # displacement is a target, not the unobserved final interval alone.
        item['turns']=[dict(ms=float(ms[i+2]),actual=float(a[0]),pred=float(p[0]),error=float(p[0]-a[0]))
                       for i,a,p,h in zip(starts,actual,predicted,holds,strict=True) if h and i+1 in turns]
    return item


def evaluate(series):
    metrics={}
    for arm in ARMS:
        memory={}
        for j,rows in enumerate(series):
            trace,storage=replay(rows,arm,memory,j)
            if arm=='snapshot' and j>=2:
                assert memory==storage
            memory=json.loads(json.dumps(storage))
            for k in METHODS+(BASE if arm=='carry' else ()):
                name=k if k in BASE or arm=='carry' else k+'_'+arm
                metrics.setdefault(name,[]).append(score(rows,trace,k,rows[0].get('id')==56))
    return metrics


def summarize(g):
    return {k:float(np.mean([r[k] for r in g if r[k] is not None])) if any(r[k] is not None for r in g) else None
            for k in ['mae','vertical','held','early']}


def report():
    raw=[]
    labels=[]
    hashes=json.loads((study.ROOT/'results.json').read_text())['hashes']
    for i in range(4):
        path=study.path('plain',i)
        assert sha256(path.read_bytes()).hexdigest()==hashes[str(path)]
        rows=study.sim.play.read(path)
        assert len(rows)==6
        raw.append(evaluate([motion_recall.public(r) for r in rows]))
        labels.extend([dict(seed=r['seed'],flex=r['flex'],order=j) for j,r in enumerate(rows)])
    real_rows,_=real.public_rows()
    logs=evaluate([[dict(id=i,q=q,u=u,ms=t) for q,u,t in zip(s.encoder,s.target,s.ms,strict=True)]
                   for i,(s,_) in real_rows.items()])
    all_rows={k:[dict(r,**l) for l,r in zip(labels,[r for g in raw for r in g[k]],strict=True)] for k in raw[0]}
    def split(data,fn):
        return {k:summarize([r for j,r in enumerate(series) if fn(j,r)]) for k,series in data.items()}
    stats={name:split(all_rows,lambda j,r:(r['order']<2)==(name=='initial') and
                      (name in ('initial','later') or (name=='flex')==r['flex']))
           for name in ('initial','later','rigid','flex')}
    for name in ['desk_initial','desk_later','desk']:
        stats[name]=split(logs,lambda j,r:name=='desk' or (name=='desk_initial')==(j<2))
    checks={}
    for k in METHODS:
        s=stats['later']
        trim={}
        for alt in (*BASE,*(k+'_'+a for a in ARMS[1:])):
            gain=[b['mae']-a['mae'] for a,b in zip(all_rows[k],all_rows[alt],strict=True) if a['order']>=2 and a['n']]
            trim[alt]=(sum(gain)-max(gain))/(len(gain)-1)
        passed=(s[k]['mae']<=.90*s['unchanged']['mae'] and min(trim.values())>0 and
                all(stats[z][k]['mae']<stats[z]['unchanged']['mae'] for z in ['rigid','flex']) and
                s[k]['vertical']<s['unchanged']['vertical'] and stats['desk'][k]['held']<=stats['desk']['unchanged']['held'])
        checks[k]=dict(passed=passed,trim=trim)
    return dict(stats=stats,checks=checks,records=all_rows,logs=logs)


if __name__=='__main__':
    start=process_time()
    d=report()
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print(d['checks'])
    for k,r in d['stats']['later'].items():
        print(k,*[round(v,5) for v in r.values()],round(d['stats']['desk'][k]['held'],5))
    print('CPU',process_time()-start)
