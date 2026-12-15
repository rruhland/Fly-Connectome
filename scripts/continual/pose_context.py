"""CL122. Route movement experience by support in public posture space."""
from pathlib import Path
from time import process_time
import numpy as np
from . import local_gain as l, table_drop as other
from .local_gain import drop,prior,payload,packet,quantize,_read,_write,digest

ROOT = Path('artifacts/cl122_pose_context')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('pose','reset','frozen','pooled','magnitude','oracle','cold','half')


class Bank:
    """CL121 local ridge with an append-only array to avoid rebuilding old rows."""
    def __init__(self):
        self.data = np.empty((5,4096,6))
        self.n = 0

    def update(self,obs,target):
        x,key,q = obs
        self.data[:,self.n,:2] = x[:,:2]
        self.data[:,self.n,2:5] = key
        self.data[:,self.n,5] = quantize(target)-q
        self.n += 1

    def predict(self,obs):
        x,key,q = obs
        if not self.n:
            return q+.5*x[:,1]
        d = self.data[:,:self.n]
        dist = ((d[:,:,2:5]-key[:,None])**2).sum(2)
        n = min(32,self.n)
        idx = np.argpartition(dist,n-1,axis=1)[:,:n]
        selected = d[np.arange(5)[:,None],idx]
        a,y = selected[:,:,:2],selected[:,:,5]
        at = a.transpose(0,2,1)
        coef = np.linalg.solve(at@a+l.SCALE**2*np.eye(2),
             at@y[:,:,None]+l.SCALE**2*np.array([[0.],[.5]]))[:,:,0]
        return q+(coef*x[:,:2]).sum(1)


class Agent:
    def __init__(self,role,training):
        self.role = role
        self.banks = [Bank(),Bank()]
        self.support = np.stack([obs[2] for obs,_ in training])
        if role not in ('cold','half'):
            for obs,truth in training:
                i = small(obs) if role=='magnitude' else 0
                self.banks[i].update(obs,truth)

    def issue(self,obs,table):
        if self.role=='oracle':
            i = int(not table)
        elif self.role=='magnitude':
            i = small(obs)
        elif self.role in ('pooled','cold','half'):
            i = 0
        else:
            i = int(not np.any(np.all(abs(self.support-obs[2])<=.5,axis=1)))
        return i,self.banks[i].predict(obs)

    def block(self,steps,table,update=True):
        if update and self.role=='reset' and not table:
            self.banks[1] = Bank()
        if update and self.role=='cold':
            self.banks[0] = Bank()
        errors,bank = [],[]
        for obs,y in steps:
            i,pred = self.issue(obs,table)
            bank.append(i)
            errors.append(float(abs(pred-y).mean()*1000))
            if update and self.role not in ('half','frozen'):
                self.banks[i].update(obs,y)
        return dict(errors=errors,secondary=sum(bank))


def small(obs):
    return int(max(abs(obs[0][:,2]))<.01976)


def table_samples():
    ids = [r['launch'] for r in _read(payload.base.ROOT/'cases.json')['rows']]
    d,_ = payload.load('original')
    with np.load(prior.authority.DATA) as f:
        limits = f['limits'][0]
    practice = prior.archived({k:v[61:] for k,v in d.items()},ids[61:],limits)
    tests = prior.archived(d,ids[:61],limits)
    assert len(tests)==60 and len(practice)==142 and set(ids[61:]).isdisjoint(ids[:61])
    def sample(s,t):
        return packet(s.q[t-1],s.q[t],s.ref[t],s.ref[t+1]),s.q[t+1]
    return [sample(s,i) for s in practice for i in range(1,s.end)],[sample(s,s.end-1) for s in tests]


def inputs(file):
    record = _read(file)
    q,ref = (np.array([h[j][:5] for h in record['history']]) for j in (0,1))
    stride,lo,hi = np.array(record['limits'])[:,:5]
    trials = record['trial']
    assert trials['view']=='wrist'
    goals = np.clip(ref[6:126]+stride*np.array(trials['actions'])[6:126,:5],lo,hi)
    np.testing.assert_allclose(goals,ref[7:127],atol=1.e-10,rtol=0.)
    return [(packet(q[i-1],q[i],ref[i],g),q[i+1]) for i,g in enumerate(goals,6)]


def run(role,training,probes,drops):
    learner = Agent(role,training)
    before = learner.block(probes,True,False)
    a,b = [],[]
    for i,steps in enumerate(drops):
        a.append(learner.block(steps,False))
        b.append(learner.block(probes[15*i:15*(i+1)],True))
    after = learner.block(probes,True,False)
    e = np.array([row['errors'] for row in a])
    return dict(drops=a,table=b,before=float(np.mean(before['errors'])),after=float(np.mean(after['errors'])),
                table_mae=float(np.mean([row['errors'] for row in b])),first=float(e[0].mean()),
                early=e[:,:5].mean(1).tolist(),later=float(e[1:].mean()),all=float(e.mean()),
                drop_secondary=sum(r['secondary'] for r in a),table_secondary=sum(r['secondary'] for r in b))


def assess(r):
    a = r['pose']
    c = np.array(a['early'][1:])
    reset = np.array(r['reset']['early'][1:])
    gain = reset-c
    pooled = np.array([row['errors'] for row in r['pooled']['drops']]).mean(1)
    delta = pooled-np.array([row['errors'] for row in a['drops']]).mean(1)
    retain = max(a['after'],a['table_mae'])<1.1*a['before']
    return dict(early=bool(c.mean()<.9*reset.mean() and gain.sum()>gain.max()),
                pooled=bool(a['all']<.9*r['pooled']['all'] and delta.sum()>delta[1:].max()),
                retain=retain)


def report():
    start = process_time()
    files = {PLAN,Path(__file__),Path(l.__file__),Path(prior.__file__),Path(prior.job.__file__),
             l.ROOT/'results.json',prior.authority.DATA,payload.ROOT/'original.json',payload.base.ROOT/'cases.json'}
    training,probes = table_samples()
    results = {}
    for key in ('shift','twist'):
        drops = []
        for i in range(4):
            path = drop.DROPS/f'shift-{i}-ramp.json.gz' if key=='shift' else other.ROOT/f'{i}-carry.json.gz'
            meta = l.ROOT/'results.json' if key=='shift' else other.ROOT/f'run-{i}.json'
            assert digest(path)==_read(meta)['pins'][str(path)]
            files.update([path,meta])
            drops.append(inputs(path))
        r = {k:run(k,training,probes,drops) for k in ROLES}
        results[key] = dict(roles=r,criteria=assess(r))
    return dict(panels=results,passed=all(all(d['criteria'].values()) for d in results.values()),
                cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['passed'])
    for panel,r in d['panels'].items():
        print(panel,r['criteria'])
        for k,s in r['roles'].items():
            print(k,np.round([s['first'],np.mean(s['early'][1:]),s['later'],s['all'],s['before'],
                              s['table_mae'],s['after']],3),s['drop_secondary'],s['table_secondary'])
