"""CL326. Does the map learned earlier actually explain later joint movement?"""
from pathlib import Path
from time import process_time
import numpy as np
from . import forward_coordination as policy,forward_coordination_trials as source
from .forward_coordination_trials import job,digest,_read,_write

ROOT = Path('artifacts/cl326_motor_evidence')


def probability(log_odds):
    return float(.5+.5*np.tanh(log_odds/2))


class Evidence:
    def __init__(self,models):
        self.memory = policy.Map('carry',models)
        self.total = self.last = 0.

    def weight(self):
        return probability(self.total)

    def update(self,observed,ref,issued,limits):
        candidate = self.memory.read()
        refs = policy.reconstruct(np.stack([policy.EYE,candidate]),issued[:policy.WINDOW],ref,limits)
        q = observed[:policy.WINDOW+1]
        predictions = policy.forecast(self.memory.model,q,refs,'carry')
        errors = (predictions-q[2:].ravel()).reshape(2,-1,5)
        mse = (errors**2).mean(1).sum(1)
        self.last = float((mse[0]-mse[1])/(2*.012**2))
        self.total += self.last
        self.memory.update(q,ref,issued,limits)
        return mse.tolist()


def summarize(rows,k):
    return [[float(np.mean([r[k] for r in rows if r['panel']==p and r['n']>=5])) for p in range(3)],
            float(np.mean([r[k] for r in rows if r['n']>=5]))]


def criterion(g):
    x,y,z = g
    return x[1]<=.25 and min(y[1],z[1])>=.65 and all(a<min(b,c) for a,b,c in zip(x[0],y[0],z[0],strict=True))


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),job.motor.BANK}
    files.update(Path(v.__file__) for v in (job,job.motor,source,policy,policy.forward))
    data,_ = job.practice.load(files)
    lag = policy.fit(data['q'][:,0],data['ref'])
    limits = job.motor.Motor(False).limits
    results = {}
    for role in ('carry','frozen'):
        j = policy.ROLES.index(role)
        groups = []
        for slot in range(3):
            path = source.ROOT/f'case-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            rows = []
            for r in d['rows']:
                if r['n']==0:
                    m = Evidence(lag)
                assert m.memory.n==r['n']
                if role=='carry':
                    np.testing.assert_array_equal(m.memory.read(),r['maps'][j])
                w,last = m.weight(),probability(m.last)
                loss = m.update(np.array(r['enc'][j]),np.array(r['h']['ref'][:5]),np.array(r['issued'][j]),limits)
                rows.append(dict(n=r['n'],panel=r['panel'],launch=r['launch'],weight=w,latest=last,
                                 loss=loss,evidence=m.last))
            groups.append(dict(rows=rows,weight=summarize(rows,'weight'),latest=summarize(rows,'latest')))
        results[role] = dict(groups=groups,passed=criterion([g['weight'] for g in groups]))
    return dict(cpu=process_time()-start,results=results,passed=all(g['passed'] for g in results.values()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'])
    for k,g in r['results'].items():
        for v in g['groups']:
            print(k,np.round([*v['weight'][0],v['weight'][1],v['latest'][1]],3))
