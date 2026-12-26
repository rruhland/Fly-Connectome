"""CL1237. Separate prior training, within-drop and cross-drop camera learning."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
from time import process_time
import numpy as np
from . import cue_lessons as task,cue_play

ROOT = Path('artifacts/cl1237_revision_audit')
MODES = ('retained','within','continual','cold')


class Fit:
    def __init__(self,model,mode):
        self.mode = mode
        self.n = len(model['w'])
        self.a = np.linalg.inv(model['inverse']) if mode!='cold' else np.eye(self.n)*8
        self.b = self.a@model['w'] if mode!='cold' else np.zeros(self.n)

    def predict(self,x):
        return float(np.clip(np.dot(np.linalg.solve(self.a,self.b),x[:self.n]),-65.,65.))

    def observe(self,x,y):
        if self.mode!='retained':
            x = np.asarray(x[:self.n])
            self.a += np.outer(x,x)
            self.b += x*y


def replay(rows,model,verify=False):
    learned,records,missing = [],[],[]
    for g,r in rows:
        if not r['offer']:
            pool = {k:{m:Fit(model[k],m) for m in MODES} for k in ('motor','optical')}
        for k in pool:
            pool[k]['within'] = Fit(model[k],'within')
        hits = r['contacts']
        forecasts = {j:(n,x) for j,n,x in task.forecasts(r)}
        observations = {v['at']:v for v in task.lessons(r)}
        matched = set()
        for j,t in enumerate(r['trace']):
            if j in forecasts:
                n,x = forecasts[j]
                predicted = {k:{m:f.predict(x) for m,f in fits.items()} for k,fits in pool.items()}
                if verify:
                    assert abs(predicted['motor']['continual']-t['example']['ms'])<1.e-7
                if n+1<len(hits) and t['obs']['now']<hits[n+1]['time']:
                    matched.add(n+2)
                    error = (t['effect']['cue']['time']-.5-hits[n+1]['time'])*1000
                    active = all(h['rise']>=.045 and h['speed']>.05 for h in hits[1:n+1])
                    records.append(dict(seed=r['seed'],group=g,offer=r['offer'],contact=n+2,
                                        powered=active,error=error,predicted=predicted))
            if j in observations:
                v = observations[j]
                for fits in pool.values():
                    for f in fits.values():
                        f.observe(v['x'],v['y'])
                contact = v['n']+2
                hit = hits[contact-1] if len(hits)>=contact else None
                powered = bool(hit and hit['rise']>=.045 and hit['speed']>.05)
                learned.append(dict(seed=r['seed'],contact=contact,matched=contact in matched,powered=powered))
        missing.extend([r['seed'],m] for m in range(3,len(hits)+1) if m not in matched)
    return dict(rows=records,lessons=learned,missing=missing)


def stats(v):
    d = dict(n=len(v),raw=mean(abs(r['error']) for r in v))
    for k in ('motor','optical'):
        def loss(r,m):
            return abs(r['error']+r['predicted'][k][m])
        out = d[k] = {}
        for m in MODES:
            errors = [loss(r,m) for r in v]
            groups = [sum(loss(r,'retained')-loss(r,m) for r in v if r['group']==g) for g in range(4)]
            out[m] = dict(mean=mean(errors),median=median(errors),gains=groups,outside=sum(groups)-max(groups))
    return d


def main():
    start = process_time()
    model = json.loads(task.FIT.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    data = {}
    for folder,role in [(task.BASE,'fresh'),(cue_play.ROOT,'continual')]:
        src = folder/'results.json'
        files.update([src,*map(Path,json.loads(src.read_text())['pins'])])
        d = data[role] = replay(task.rows(folder,(role,)),model,role=='continual')
        rows = d['rows']
        d['stats'] = dict(all=stats(rows),first=stats([r for r in rows if not r['offer']]),
            later=stats([r for r in rows if r['offer']]),
            fourth=stats([r for r in rows if r['contact']==4 and r['powered']]))
        print(role,len(d['lessons']),len(d['missing']))
    d = dict(data=data,cpu=process_time()-start,pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
