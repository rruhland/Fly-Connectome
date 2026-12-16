"""CL356. Predict the current public position from delayed camera packets."""
from collections import deque
from copy import deepcopy
from pathlib import Path
from time import process_time,perf_counter_ns
import numpy as np
from . import reversals as data
from .reversals import _read,_write,digest

ROOT = Path('artifacts/cl356_packet_age')
NAMES = ('carry','cold','frozen','stale','velocity','gravity','drag','mean')


def project(x,dt):
    p,v = x[:3],x[3:]
    linear = p+dt*v
    gravity = linear+[0.,0.,-4.905*dt*dt]
    return p,linear,gravity,gravity-.065*dt*dt*np.linalg.norm(v)*v


def features(x,prev):
    v = x[3:]
    delta = v-prev[3:] if prev is not None else np.zeros(3)
    residual = np.zeros(3) if prev is None else 60*(x[:3]-prev[:3])-v
    # A bounded feature map shared across camera orientations in world coordinates.
    return np.r_[1.,v/3,np.linalg.norm(v)*v/12,np.tanh(delta/.3),np.tanh(residual/.25),
            np.tanh((x[2]-1.)/.15),np.tanh((x[2]-.82)/.04)*v[2],float(prev is None)]


class Model:
    def __init__(self):
        self.a = 8.*np.eye(16)
        self.b = np.zeros((16,3))
        self.w = self.b.copy()
        self.n = 0
        self.mean = np.zeros(3)

    def update(self,x,y):
        # Smoothly limit the influence of a surprise in the error per second.
        w = 1/np.sqrt(1+np.sum((y-x@self.w)**2)/.25**2)
        self.a *= .998
        self.a += w*np.outer(x,x)
        self.b *= .998
        self.b += w*np.outer(x,y)
        self.w = np.linalg.solve(self.a,self.b)
        self.n += 1
        self.mean += (y-self.mean)/self.n


class Observer:
    def __init__(self,age,initial=None):
        assert age in (1,3)
        self.age = age
        self.dt = age/60
        self.carry = Model() if initial is None else deepcopy(initial)
        self.cold = Model()
        self.frozen = deepcopy(self.carry)
        self.reset()

    def reset(self):
        self.history = deque()
        self.prev = None

    def receive(self,x):
        """At wall tick t receive x[t-age]. Only now score x[t-2*age] -> x[t-age]."""
        if len(self.history)==self.age:
            item = self.history.popleft()
            if item is not None and x is not None:
                f,base = item
                label = (x[:3]-base)/self.dt
                self.carry.update(f,label)
                self.cold.update(f,label)
        item = pred = None
        if x is not None:
            p,l,g,d = project(x,self.dt)
            f = features(x,self.prev)
            item = f,d
            corrections = np.asarray([f@model.w for model in (self.carry,self.cold,self.frozen)])
            pred = np.vstack([d+self.dt*corrections,p,l,g,d,d+self.dt*self.carry.mean])
        self.history.append(item)
        self.prev = x
        return pred


def point(observer,stream,hits):
    observer.reset()
    stream = [np.asarray(x) if x is not None else None for x in stream]
    rows = []
    elapsed = []
    for t in range(len(stream)):
        source = t-observer.age
        if source<0:
            rows.append(dict(t=t,status='latency'))
            continue
        begin = perf_counter_ns()
        prediction = observer.receive(stream[source])
        elapsed.append(perf_counter_ns()-begin)
        x = stream[t]
        if prediction is None:
            rows.append(dict(t=t,status='both' if x is None else 'origin'))
        elif x is None:
            rows.append(dict(t=t,status='target'))
        else:
            error = np.linalg.norm(prediction-x[:3],axis=1)
            rows.append(dict(t=t,status='valid',error=error.tolist(),pre=any(0<k-t<=6 for k in hits),
                 writes=observer.carry.n))
    return rows,elapsed


def summary(rows):
    from collections import Counter
    valid = [r for r in rows if r['status']=='valid']
    def stats(subset):
        if not subset:
            return dict(n=0)
        e = np.asarray([r['error'] for r in subset])
        return dict(n=len(e),mean=dict(zip(NAMES,e.mean(0).tolist(),strict=True)),
                    median=dict(zip(NAMES,np.median(e,axis=0).tolist(),strict=True)))
    return dict(counts=dict(Counter(r['status'] for r in rows)),all=stats(valid),
                pre=stats([r for r in valid if r['pre']]))


def ratio(result):
    m = result['all']['mean']
    return m['carry']/min(m[k] for k in NAMES[3:])


def evaluate(age,games,drops):
    learner = Observer(age)
    table,release,first,initial,timing = [],[],[],[],[]
    for g in games:
        segment = []
        for p in g['points']:
            hits = [e['step'] for e in p['events'] if e['kind']=='contact' and e['side']==1]
            rows,ns = point(learner,[v[1] for v in p['obs']],hits)
            timing.extend(ns)
            segment.extend([dict(point=p['point_index'],**r) for r in rows])
        table.append(segment)
    for r in drops:
        agent = Observer(age,learner.carry)
        hits = [e['step'] for e in r['trial']['events'] if e['kind']=='contact']
        rows,ns = point(agent,[v[0] for v in r['history']],hits)
        timing.extend(ns)
        release.append(rows)
        valid = [k for k in rows if k['status']=='valid']
        first.append(valid[:20])
        initial.extend([k for k in valid if k['writes']==learner.carry.n])
    scores = dict(table=summary(sum(table,[])),late=summary(sum(table[12:],[])),
                  wrist=summary(sum(release,[])),first=summary(sum(first,[])),initial=summary(initial),
                  drops=[summary(k) for k in first],policies=NAMES,
                  p99_us=float(np.percentile(timing,99)/1000))
    m = scores['first']['all']['mean']
    passed = ratio(scores['late'])<=.9 and ratio(scores['first'])<=.9 and m['carry']<min(m['cold'],m['frozen'])
    scores['cleared'] = passed and sum(ratio(d)<1 for d in scores['drops'])>=3
    return scores,dict(table=table,releases=release)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(data.__file__),Path(data.play.__file__),Path(data.wrist.__file__)}
    def load(path):
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d
    games = load(data.play.ROOT/'center'/'live-0.json.gz')['games']
    drops = []
    for slot in range(4):
        d = load(data.wrist.ROOT/f'case-{slot}.json.gz')
        r, = [k for k in d['rows'] if k['role']=='online']
        drops.append(r)
    assert len(games)==24
    scores = {}
    for age in (1,3):
        s,rows = evaluate(age,games,drops)
        path = ROOT/f'errors-{age}.json.gz'
        _write(path,rows)
        files.add(path)
        scores[str(age)] = s
        for name in ('late','first','wrist','initial'):
            m = s[name]['all']
            print(age,name,m['n'],[round(v*1000,2) for v in m['mean'].values()])
    return dict(cpu=process_time()-start,scores=scores,passed=scores['3']['cleared'],
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['passed'])
