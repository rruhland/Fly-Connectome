"""CL121. Estimate tracking gain in the neighborhood of a movement."""
from pathlib import Path
from time import process_time
import numpy as np
from . import drop_motion as drop, motion_memory_score as prior
from .motion_memory_score import _read,_write,digest,payload
from .motion_memory import quantize
from .joint_response import Response

ROOT = Path('artifacts/cl121_local_gain')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('carry','frozen','cold','wins','faults','global','global_cold','half','reference','stationary')
SCALE = .004


def packet(prev,q,ref,goal):
    prev,q = quantize(prev),quantize(q)
    x = np.stack([q-prev,goal-q,goal-ref],axis=1)
    return x,np.arcsinh(x/SCALE),q


class Local:
    def __init__(self):
        self.rows = []
        self.data = None

    def write(self,obs,following):
        x,key,q = obs
        self.rows.append((x[:,:2],key,quantize(following)-q))
        self.data = None

    def predict(self,obs):
        x,key,q = obs
        if not self.rows:
            return q+.5*x[:,1]
        if self.data is None:
            self.data = tuple(np.stack(col,axis=1) for col in zip(*self.rows,strict=True))
        design,keys,labels = self.data
        dist = ((keys-key[:,None])**2).sum(2)
        n = min(32,len(self.rows))
        idx = np.argpartition(dist,n-1,axis=1)[:,:n]
        rows = np.arange(5)[:,None]
        a,y = design[rows,idx],labels[rows,idx]
        at = a.transpose(0,2,1)
        coef = np.linalg.solve(at@a+SCALE**2*np.eye(2),
             at@y[:,:,None]+SCALE**2*np.array([[0.],[.5]]))[:,:,0]
        return q+(coef*x[:,:2]).sum(1)


def practice(strokes):
    global_fit = Response()
    local = {k:Local() for k in ('carry','wins','faults')}
    for s in strokes:
        for i in range(1,s.end):
            prev,q,after = s.q[i-1:i+2]
            obs = packet(prev,q,s.ref[i],s.ref[i+1])
            for role in ('carry','wins' if s.win else 'faults'):
                local[role].write(obs,after)
            global_fit.observe(quantize(prev),obs[2],s.ref[i+1],quantize(after))
    return local,global_fit


def replay(earlier,fit,q,ref,actions,limits):
    from copy import deepcopy
    local = {k:Local() for k in earlier}
    for k,m in earlier.items():
        local[k].rows = m.rows.copy()
    local['cold'] = Local()
    global_fit,empty = deepcopy(fit),Response()
    predictions = []
    stride,lo,hi = limits[:,:5]
    for i in range(6,126):
        prev,now = q[i-1:i+1]
        goal = np.clip(ref[i]+stride*actions[i,:5],lo,hi)
        obs = packet(prev,now,ref[i],goal)
        state = quantize(prev),obs[2],goal
        pred = {k:m.predict(obs) for k,m in local.items()}
        pred.update(frozen=earlier['carry'].predict(obs),half=(obs[2]+goal)/2.,
                    reference=goal,stationary=obs[2])
        for role,learner in [('global',global_fit),('global_cold',empty)]:
            pred[role] = obs[2]+learner.predict(*state)[0]
        predictions.append(np.stack([pred[k] for k in ROLES]))
        np.testing.assert_allclose(goal,ref[i+1],rtol=0.,atol=1.e-10)
        for m in local.values():
            m.write(obs,q[i+1])
        for learner in (global_fit,empty):
            learner.observe(*state,quantize(q[i+1]))
    return np.array(predictions),local['carry']


def revisit(memory,probes):
    def one(s):
        obs = packet(s.q[-3],s.q[-2],s.ref[-2],s.ref[-1])
        return abs(memory.predict(obs)-s.q[-1]).mean()*1000
    return float(np.mean([one(s) for s in probes]))


def grade(rows,before):
    errors = np.array([r['errors'] for r in rows])
    stats = {}
    for name,sl in [('first',slice(1)),('first5',slice(5)),('first60',slice(60)),('later',slice(60,None))]:
        per_drop = errors[:,sl].mean(1)
        gain = per_drop-per_drop[:,0:1]
        stats[name] = dict(mean=dict(zip(ROLES,per_drop.mean(0).tolist(),strict=True)),
                omit=dict(zip(ROLES,((gain.sum(0)-gain.max(0))/(len(gain)-1)).tolist(),strict=True)))
    def beats(name,role,ratio):
        scores = stats[name]['mean']
        return scores['carry']<ratio*scores[role] and stats[name]['omit'][role]>0.
    transfer = all(beats(k,j,.9 if j=='cold' else 1.) for j in ('cold',*ROLES[5:])
                   for k in ('first','first5'))
    retained = all(r['revisit']<before*1.1 for r in rows)
    adaptation = retained and all(beats('later',j,.9 if j=='frozen' else 1.)
                                  for j in ('frozen','cold','global','global_cold'))
    return dict(transfer=transfer,adaptation=adaptation,stats=stats,rows=rows)


def report():
    start = process_time()
    cases = payload.base.ROOT/'cases.json'
    plan = drop.DROPS/'protocol.json'
    meta = drop.ROOT/'results.json'
    files = {Path(__file__),PLAN,cases,plan,meta,prior.authority.DATA,payload.ROOT/'original.json',
             Path(prior.__file__),Path(prior.job.__file__),Path(__file__).with_name('joint_response.py')}
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    ids = [r['launch'] for r in _read(cases)['rows']]
    d,_ = payload.load('original')
    with np.load(prior.authority.DATA) as f:
        limits = f['limits'][0]
    strokes = prior.archived({k:v[61:] for k,v in d.items()},ids[61:],limits)
    probes = prior.archived(d,ids[:61],limits)
    assert len(strokes)==142 and len(probes)==60 and set(ids[:61]).isdisjoint(ids[61:])
    local,global_fit = practice(strokes)
    before = revisit(local['carry'],probes)
    panels = {}
    for panel in ('shift','native'):
        rows = []
        for i,(seed,_) in enumerate(_read(plan)['jobs']):
            path = drop.DROPS/f'{panel}-{i}-ramp.json.gz'
            files.add(path)
            record = _read(path)
            assert record['trial']['seed']==seed
            q,ref = [np.array([h[k][:5] for h in record['history']]) for k in (0,1)]
            pred,new = replay(local,global_fit,q,ref,np.array(record['trial']['actions']),np.array(record['limits']))
            err = abs(pred-q[7:127,None]).mean(2)*1000
            rows.append(dict(seed=seed,errors=err.tolist(),revisit=revisit(new,probes)))
        panels[panel] = grade(rows,before)
    gates = {k:all(m[k] for m in panels.values()) for k in ('transfer','adaptation')}
    return dict(panels=panels,gates=gates,before=before,n={k:len(m.rows) for k,m in local.items()},
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},cpu=process_time()-start)


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['gates'],r['cpu'],r['before'],r['n'])
    print(ROLES)
    for k,d in r['panels'].items():
        print(k,d['transfer'],d['adaptation'],[round(a['revisit'],3) for a in d['rows']])
        for name,row in d['stats'].items():
            print(name,np.round(list(row['mean'].values()),3))
