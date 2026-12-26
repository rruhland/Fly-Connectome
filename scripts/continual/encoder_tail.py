"""CL1120. Fit motion remaining after a measured deviation from the joint response."""
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import position_response as study
from .position_response import desk,digest

ROOT = Path('artifacts/cl1120_encoder_tail')
H = 4


class Tail:
    """Independent direct horizon predictions. Only observed commands enter labels."""
    def __init__(self):
        self.clear()
        self.reset()

    def clear(self):
        self.gram = np.tile(np.eye(3)*.25,(H,3,1,1))
        self.rhs = np.zeros((H,3,3))

    def reset(self):
        self.u = np.zeros((10,3))
        self.q = []
        self.queue = []

    def observe(self,q,w,learn=True):
        q = np.array(q)
        self.q.insert(0,q)
        del self.q[3:]
        du = np.diff(-self.u,axis=0)
        if learn:
            for h,(x,weights) in enumerate(self.queue):
                residual = q-self.q[1]-(weights*du[:8].T).sum(axis=1)
                self.gram[h] += x[:,:,None]*x[:,None,:]
                self.rhs[h] += x*residual[:,None]
        x = np.zeros((3,3))
        x[:,0] = q-self.u[8]-(w*(self.u[:8]-self.u[8]).T).sum(axis=1)
        for i in range(len(self.q)-1):
            x[:,i+1] = self.q[i]-self.q[i+1]-(w*du[i:i+8].T).sum(axis=1)
        self.queue.insert(0,(x,w.copy()))
        del self.queue[H:]
        beta = np.linalg.solve(self.gram,self.rhs[...,None])[...,0]
        return (beta*x).sum(axis=2)

    def accept(self,u):
        self.u[1:] = self.u[:-1].copy()
        self.u[0] = u


def histories(files):
    logs,_ = desk.public_rows()
    real = [([dict(u=u,q=q) for q,u in zip(t.encoder,t.target,strict=True)],0) for t,_ in logs.values()]
    yield 'real',real
    for g in range(4):
        p = ROOT.parent/'cl1096_drifting_desk'/f'part-{g}.json.gz'
        files.add(p)
        with gzip.open(p) as f:
            rows = json.load(f)
        seq = []
        for r in rows:
            if r['role']!='carry':
                continue
            pre = r['warm']+r['idle']+r['prefix']['prep']
            j = next((i for i,t in enumerate(r['trace']) if t['started']),None)
            seq.append((list(map(study.readout,pre+r['trace'])),len(pre)+j if j is not None else None))
        yield str(g),seq


def evaluate(seq,initial,real):
    w = np.array(initial['mean'])
    precision = np.linalg.inv(initial['P'])
    target = precision@w
    carry,local = Tail(),Tail()
    records = []
    for j,(history,start) in enumerate(seq):
        if not j or real:
            carry.reset()
            local.reset()
        local.clear()
        q,u = (np.array([r[k] for r in history]) for k in ('q','u'))
        for i,(now,issued) in enumerate(zip(q,u,strict=True)):
            if carry.q:
                x = (np.eye(3)[:,:,None]*np.diff(-carry.u[:9],axis=0).T[:,None,:]).reshape(3,24)
                precision += x.T@x
                target += x.T@(now-carry.q[0])
                w = np.linalg.solve(precision,target)
            bank = w.reshape(3,8)
            updates = [m.observe(now,bank) for m in (carry,local)]
            if start is not None and start<=i<start+14 and i+H<len(q):
                # Reconstruct the base response at each interval under the
                # actual later writes for scoring only. The corrections above
                # were computed before even the current command was available.
                commands = np.vstack([carry.u[:8][::-1],u[i:i+H]])
                delta = np.diff(commands,axis=0)
                prior = np.array([(bank*delta[h:h+8][::-1].T).sum(axis=1) for h in range(H)])
                v = np.diff(q[i:i+H+1],axis=0)@study.LEVER
                prev = (now-q[i-1])@study.LEVER if i else 0.
                for h in range(H):
                    pred = [float((prior[h]+d)@study.LEVER) for d in (0,updates[0][h],updates[1][h])]
                    records.append(dict(episode=j,tick=i-start,h=h+1,previous=float(prev),speed=float(v[h]),
                                        prediction=pred,held=bool(np.all(delta[7:8+h]==0))))
            for m in (carry,local):
                m.accept(issued)
    return records


def errors(rows):
    stats = {}
    for name,test in [('all',lambda r:True),('first',lambda r:r['episode']==0),
                      ('later',lambda r:r['episode']>0),('held',lambda r:r['held']),
                      ('moving',lambda r:abs(r['previous'])>=50),
                      ('reverse',lambda r:abs(r['previous'])>=50 and abs(r['speed'])>=50
                       and r['previous']*r['speed']<0)]:
        v = [r for r in rows if test(r)]
        x = np.array([r['prediction'] for r in v])-np.array([r['speed'] for r in v])[:,None] if v else None
        stats[name] = dict(n=len(v),**(dict(zip(('base','carry','local'),abs(x).mean(axis=0))) if v else {}))
    return stats


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(study.__file__),Path(desk.__file__),study.corrected.STATE}
    initial = json.loads(study.corrected.STATE.read_text())['broad']
    results = {k:evaluate(seq,initial,k=='real') for k,seq in histories(files)}
    stats = {}
    for k,v in [('real',results['real']),('sim',sum([results[str(g)] for g in range(4)],[]))]:
        s = errors(v)
        s['horizons'] = [errors([r for r in v if r['h']==h]) for h in range(1,H+1)]
        stats[k] = s
        print(k,{f:[round(x,2) for x in a.values()] for f,a in s.items() if f!='horizons'})
    passed = all(s['later']['carry']<min(s['later']['base'],s['later']['local']) and
                 s['reverse']['carry']<=s['reverse']['base'] for s in stats.values())
    import subprocess
    from hashlib import sha256
    d = dict(stats=stats,passed=passed,source=desk.PUBLIC,
             desk_sha=sha256(subprocess.check_output(['git','show',desk.PUBLIC])).hexdigest(),
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
