"""CL350. One correction hypothesis per past observation, with continuous recall."""
from pathlib import Path
from time import process_time,perf_counter_ns
from itertools import zip_longest
import numpy as np
from . import surface_memory as surface,surface_switch as switch,continual_arrival_trials as regular
from . import optical_servo as changed
from .optical_servo import motor,digest,_read,_write

ROOT = Path('artifacts/cl350_error_archive')
NAMES = ('archive','limited','frozen','all','last','three','first','binary')
LENGTHS = (5,4,4,6,5,4)
ORDERS = ((65,24,53,65,24,53),(53,65,24,53,65,24),(24,)*6)


def normalized(d,e):
    i,s = surface.INDEX,surface.SCALE
    return d[i]/s[:,None],e[i]/s


def ridge(obs):
    if not obs:
        return np.zeros(2)
    x = np.vstack([d for d,e in obs])
    y = np.concatenate([e for d,e in obs])
    return np.linalg.solve(100*np.eye(2)+x.T@x,x.T@y)


class Archive:
    """Score what was known first. Let the new observation compete immediately."""
    def __init__(self,limit=None):
        self.limit = limit
        self.theta = np.zeros((1,2))
        self.w = np.ones(1)

    def read(self):
        return self.w@self.theta

    def update(self,x,y):
        old = self.theta@x.T-y
        # A fresh draw from the same ridge prior competes by predictive likelihood.
        cov = np.eye(len(y))+.01*x@x.T
        birth = y@np.linalg.solve(cov,y)+np.linalg.slogdet(cov)[1]
        loss = np.r_[np.sum(old*old,axis=1),birth]/2.
        prior = np.r_[.7*self.w+.15/len(self.w),.15]
        evidence = prior*np.exp(loss.min()-loss)
        self.theta = np.vstack((self.theta,ridge([(x,y)])))
        if self.limit is not None and len(evidence)>self.limit+1:
            evidence = np.delete(evidence,1)
            self.theta = np.delete(self.theta,1,axis=0)
        # Normalize after eviction. Recompute on the survivors for extreme surprises.
        if evidence.sum()==0:
            loss,prior = np.delete(loss,1),np.delete(prior,1)
            evidence = prior*np.exp(loss.min()-loss)
        self.w = evidence/evidence.sum()


class History:
    def __init__(self):
        self.long = Archive()
        self.short = Archive(2)
        self.binary = switch.Memory()
        self.obs = []

    def predict(self):
        return dict(zip(NAMES,(self.long.read(),self.short.read(),np.zeros(2),
              ridge(self.obs),ridge(self.obs[-1:]),ridge(self.obs[-3:]),ridge(self.obs[:1]),
              self.binary.read()[0]),strict=True))

    def update(self,d,e):
        x,y = normalized(d,e)
        start = perf_counter_ns()
        self.long.update(x,y)
        ns = perf_counter_ns()-start
        self.short.update(x,y)
        self.binary.write(d,e)
        self.obs.append((x,y))
        return ns


def inputs(files):
    def load(p):
        files.add(p)
        d = _read(p)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d['rows']
    a,b = [load(changed.ROOT/f'live-{i}.json.gz') for i in (0,1)]
    medium = {r['launch']:r for i in (2,3) for r in load(changed.ROOT/f'live-{i}.json.gz')}
    normal = {r['launch']:r for r in load(regular.ROOT/'case-0.json.gz')}
    rows = []
    for pair in zip_longest(a,b):
        for r in pair:
            if r is None:
                continue
            launch = r['launch']
            mid,base = medium[launch],normal[launch]
            for h in (mid['h'],base['h']):
                assert h['x']==r['h']['x']
                np.testing.assert_allclose(np.r_[h['q'],h['ref']],np.r_[r['h']['q'],r['h']['ref']],rtol=0.,atol=1.e-10)
            labels = {24:(base['tick'],np.array(base['label']))}
            for level,shot in ((53,mid),(65,r)):
                assert shot['track'][0]==r['h']['x']
                labels[level] = motor.cam.measurement(shot['track'])
            rows.append((launch,r['h'],labels))
    assert len({row[0] for row in rows})==len(rows)==sum(LENGTHS)
    return rows


def stream(player,examples,order):
    history = History()
    i = 0
    for block,(length,surface_id) in enumerate(zip(LENGTHS,order,strict=True)):
        for age in range(length):
            launch,h,labels = examples[i]
            f,d = surface.forecast(player,h)
            guesses = history.predict()
            w = history.long.w.tolist()
            tick,label = labels[surface_id]
            x,y = normalized(d,label-f)
            errors = {k:float(np.mean((y-x@g)**2)) for k,g in guesses.items()}
            ns = history.update(d,label-f)
            yield dict(launch=launch,sign=(-1,1)[i%2],block=block,age=age,level=surface_id,tick=tick,
                  theta={k:v.tolist() for k,v in guesses.items()},weights=w,mse=errors,ns=ns)
            i += 1


def summary(rows):
    def rmse(group):
        return {k:float(np.sqrt(np.mean([r['mse'][k] for r in group]))) for k in NAMES}
    return {k:rmse([r for r in rows if pred(r['block'],r['age'])]) for k,pred in dict(
             all=lambda b,i:True,entries=lambda b,i:i==0,second=lambda b,i:i==1,
             later=lambda b,i:i>1,post=lambda b,i:i>0,initial=lambda b,i:b<3,
             repeat=lambda b,i:b>=3 and i>0).items()}


def report():
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK}
    files.update(Path(m.__file__) for m in (surface,surface.prior,switch,regular,changed,motor,motor.cam))
    start = process_time()
    p = motor.Motor(False)
    observations = inputs(files)
    sessions = [list(stream(p,observations,o)) for o in ORDERS]
    groups = [summary(v) for v in sessions]
    joint = summary(sessions[0]+sessions[1])
    post,again,stock = joint['post'],joint['repeat'],groups[-1]['all']
    tests = dict(cumulative=all(v['all']['archive']<v['all']['all'] for v in groups[:2]),
           short=post['archive']<min(post['last'],post['three']),
           recall=again['archive']<again['limited'],ordinary=stock['archive']<=1.1*stock['frozen'])
    return dict(cpu=process_time()-start,tests=tests,passed=all(tests.values()),joint=joint,
        groups=groups,sessions=sessions,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['cpu'],result['tests'])
    for g in result['groups']:
        print(np.round(list(g['all'].values()),4))
    for k,v in result['joint'].items():
        print(k,np.round(list(v.values()),4))
