"""CL355. Streaming public reversal predictions, no input to the actor."""
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
from time import process_time
import numpy as np
from . import center_panel as play,apex_memory_trials as wrist,native_access as prior
from .center_panel import _read,_write,digest

ROOT = Path('artifacts/cl355_reversals')


class Stats:
    def __init__(self):
        self.a = np.zeros((2,2))
        self.b = np.zeros(2)

    def update(self,x,y):
        self.a = .98*self.a+np.outer(x,x)
        self.b = .98*self.b+x*y

    def weights(self,base):
        return np.linalg.solve(self.a+np.eye(2)*3,self.b+3*base)


class Memory:
    def __init__(self):
        self.shared = Stats()
        self.local = defaultdict(Stats)

    def predict(self,key,x):
        mean = self.shared.weights(np.array([1.,0.]))
        w = self.local[key].weights(mean)
        return max(0.,float(x@w))*.01

    def update(self,key,x,y):
        self.shared.update(x,y/.01)
        self.local[key].update(x,y/.01)

    def scale(self,x):
        return max(0.,float((self.shared.b[0]+3)/(self.shared.a[0,0]+3)*x[0]))*.01


class Session:
    def __init__(self,prior=None):
        self.carry = Memory() if prior is None else deepcopy(prior)
        self.cold = Memory()
        self.frozen = deepcopy(self.carry)

    def predict(self,key,x):
        return dict(carry=self.carry.predict(key,x),frozen=self.frozen.predict(key,x),
                    cold=self.cold.predict(key,x),global_scale=self.carry.scale(x),
                    velocity=.01*float(x[0]),lead=.01*max(0.,float(x[1])))

    def observe(self,key,x,y):
        for memory in (self.carry,self.cold):
            memory.update(key,x,y)


def stream(session,q,ref,u,limits):
    """Time t observes q[t], ref[t] before issuing u[t]. Observe labels on completion."""
    assert q.shape==ref.shape==u.shape and q.shape[1]==5
    rows,pending = [],{}
    _,lo,hi = limits[:,:5]
    for t in range(1,len(q)):
        step = q[t]-q[t-1]
        for j in list(pending):
            row = pending[j]
            sign,start = row['sign'],row['tick']
            if (hi[j]-q[t,j] if sign>0 else q[t,j]-lo[j])<=.001:
                status = 'limit'
            elif step[j]*sign<=0:
                status = 'clean'
                y = float((q[t-1,j]-q[start,j])*sign)
                assert y>=0
                session.observe((j,sign),np.asarray(row['x']),y)
                row['label'] = y
            elif u[t,j]*sign>0:
                status = 'drive'
            elif t-start>=6:
                status = 'timeout'
            else:
                continue
            row.update(status=status,end=t)
            del pending[j]
        for index in np.flatnonzero((abs(step)>=.003)&(u[t-1]*step>0)&(u[t]*step<=0)):
            j = int(index)
            assert j not in pending
            sign = int(np.sign(step[j]))
            gap = float(hi[j]-q[t,j] if sign>0 else q[t,j]-lo[j])
            x = np.array([abs(step[j]),sign*(ref[t,j]-q[t,j])])/.01
            row = dict(tick=t,j=j,sign=sign,near=bool(gap<=2*abs(step[j])+.01),gap=gap,
                       x=x.tolist(),pred=session.predict((j,sign),x),status='truncated')
            rows.append(row)
            if gap<=.001:
                row.update(status='limit',end=t)
            else:
                pending[j] = row
    return rows


def score(rows):
    items = [r for r in rows if r['status']=='clean']
    return dict(n=len(rows),near=sum(r['near'] for r in rows),counts=dict(Counter(r['status'] for r in rows)),
        clean_near=sum(r['near'] for r in items),
        mae={k:float(np.mean([abs(r['pred'][k]-r['label']) for r in items]))
             for k in items[0]['pred']} if items else {})


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(play.__file__),Path(wrist.__file__),
             Path(prior.__file__),Path(prior.game.motor.__file__),prior.game.motor.BANK}
    def load(path):
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d
    def apply(session,obs,actions,limits):
        q,ref = np.asarray(obs).transpose(1,0,2)
        return stream(session,q,ref,np.asarray(actions)[:,:5],limits)
    limits = prior.game.motor.Motor(False).limits
    learner = Session()
    games,drops = [],[]
    for g in load(play.ROOT/'center'/'live-0.json.gz')['games']:
        trial = []
        for i,p in enumerate(g['points']):
            for row in apply(learner,[v[2:4] for v in p['obs']],p['actions'],limits):
                trial.append(dict(point=i,**row))
        games.append(trial)
    for slot in range(4):
        d = load(wrist.ROOT/f'case-{slot}.json.gz')
        r, = [k for k in d['rows'] if k['role']=='online']
        drops.append(apply(Session(learner.carry),[v[1:3] for v in r['history']],
                           r['trial']['actions'],np.asarray(r['limits'])))
    assert len(games)==24
    table = score(sum(games,[]))
    wrist_all = score(sum(drops,[]))
    near = [sum(any(k['near'] for k in d) for d in group) for group in (games,drops)]
    first = [[r for r in d if r['status']=='clean'][:5] for d in drops]
    first_score = score(sum(first,[]))
    def ratio(pool):
        value = score(pool)['mae']
        if not value:
            return None
        best = min(v for k,v in value.items() if k!='carry')
        return value['carry']/best if best else None
    pooled = ratio(sum(first,[]))
    omit = [ratio(sum(first[:j]+first[j+1:],[])) for j in range(4)]
    eligible = (near[0]>=8 and near[1]>=2 and table['counts'].get('clean',0)>=20
                and wrist_all['counts'].get('clean',0)>=10)
    passed = eligible and pooled is not None and pooled<=.9 and all(r is not None and r<1 for r in omit)
    return dict(games=games,drops=drops,table=table,wrist=wrist_all,near=near,first=first_score,
                ratio=pooled,omit=omit,eligible=eligible,passed=passed,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    data = report()
    _write(ROOT/'results.json.gz',data)
    print({k:v for k,v in data.items() if k not in ('games','drops','pins')})
