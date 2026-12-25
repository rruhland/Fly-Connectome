"""CL1073. Learn temporal dependence in encoder innovations after the command fit."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import position_response as study
from .position_response import desk,digest

ROOT = Path('artifacts/cl1073_innovation_memory')
STEP = desk.STEP
ROLES = ('original','continuous','axis','clear','shared','negative')


def predict(commands,q,initial):
    # A batch precision solve reconstructs CL1071 from all previous readings.
    w = np.array(initial['mean'])
    precision = np.linalg.inv(initial['P'])
    target = precision@w
    pos = np.zeros((3,8))
    for first,u,read in zip(commands[0],commands[1],q,strict=True):
        if first:
            pos.fill(0.)
            prev = np.zeros(3)
            last = None
        matrix = (np.eye(3)[:,:,None]*pos[:,None,:]).reshape(3,24)
        yield matrix@w
        if last is not None and np.any(pos):
            precision += matrix.T@matrix
            target += matrix.T@(read-last)
            w = np.linalg.solve(precision,target)
        pos[:,1:] = pos[:,:-1].copy()
        pos[:,0] = u-prev
        last,prev = read,u


class Residual:
    def __init__(self,n):
        self.gram = np.tile(np.eye(4)*(.25**2),(n,1,1))
        self.rhs = np.zeros((n,4))
        self.history = np.zeros((3,4))

    def read(self):
        beta = np.linalg.solve(self.gram,self.rhs[:,:,None])[:,:,0]
        return (beta*self.history).sum(axis=1)

    def update(self,error):
        x = self.history
        gram = x[:,:,None]*x[:,None,:]
        rhs = error[:,None]*x
        if len(self.gram)==1:
            self.gram[0] += gram.sum(0)
            self.rhs[0] += rhs.sum(0)
        else:
            self.gram += gram
            self.rhs += rhs
        x[:,1:] = x[:,:-1].copy()
        x[:,0] = error


def evaluate(history,initial,real):
    sequence,offsets = [],[]
    for r in history:
        before = len(sequence)
        sequence.extend(r['prefix']+r['play'])
        offsets.append((before,before+len(r['prefix']),len(sequence)))
    q,u = (np.array([x[k] for x in sequence]) for k in ('q','u'))
    starts = np.zeros(len(q),dtype=bool)
    starts[[b for b,_,_ in offsets] if real else [0]] = True
    moving = np.stack(list(predict((starts,u),q,initial)))
    local = np.zeros_like(q)
    for j,(_,a,b) in enumerate(offsets):
        local[a:b] = np.array(list(predict(([True]+[False]*(b-a-1),u[a:b]-history[j]['origin']),
                                          q[a:b],initial)))
    memories = dict(axis=Residual(3),shared=Residual(1),clear=Residual(3))
    rows = []
    for j,(begin,lo,hi) in enumerate(offsets):
        memories['clear'] = Residual(3)
        for i in range(begin,hi):
            if starts[i]:
                for m in memories.values():
                    m.history.fill(0.)
            else:
                estimates = dict(original=local[i],continuous=moving[i],
                                 negative=moving[i]-memories['axis'].history[:,0])
                estimates.update({k:moving[i]+m.read() for k,m in memories.items()})
                y = q[i]-q[i-1]
                for m in memories.values():
                    m.update(y-moving[i])
                if i<=lo:
                    continue
                prev = np.rint((q[i-1]-q[i-2])/STEP) if i>lo+1 else np.zeros(3)
                held = i>lo+1 and np.array_equal(u[i-1],u[i-2])
                for axis,truth in enumerate(y):
                    rows.append(dict(episode=j,interval=i-lo-1,axis=axis,held=held,
                                     previous=int(prev[axis]),truth=float(truth),
                                     prediction={k:float(p[axis]) for k,p in estimates.items()}))
    return rows


def grade(rows):
    y = np.array([r['truth'] for r in rows])
    prev = np.array([r['previous'] for r in rows])
    held = np.array([r['held'] for r in rows])
    opp = abs(prev)>=2
    rev = opp & (abs(np.rint(y/STEP))>=2) & (prev*y<0)
    masks = dict(all=np.ones(len(rows),bool),held=held,changed=~held,opportunity=opp,reversal=rev)
    stats = {}
    for k in ROLES:
        p = np.array([r['prediction'][k] for r in rows])
        called = opp & (abs(p)>=2*STEP) & (p*prev<0)
        stats[k] = dict(sign=int(sum(rev & (y*p>0))),correct=int(sum(rev & called)),
                        false=int(sum(~rev & called)),**{name:float(abs(p[m]-y[m]).mean()) if m.any() else None
                        for name,m in masks.items()})
    return dict(stats=stats,n={k:int(sum(v)) for k,v in masks.items()},
                reversals=[r for r,b in zip(rows,rev,strict=True) if b])


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(study.__file__),Path(desk.__file__),
             study.ROOT/'results.json',study.corrected.STATE}
    initial = json.loads(study.corrected.STATE.read_text())['broad']
    data,_ = study.sessions(files)
    all_rows = [evaluate(v,initial,i==4) for i,v in enumerate(data)]
    real = all_rows[-1]
    result = dict(real=grade(real),sim=grade(sum(all_rows[:-1],[])),
                  by_activation=[grade([r for r in real if r['episode']==j]) for j in range(8)])
    other = json.loads((study.ROOT/'results.json').read_text())
    for k in ROLES[:2]:
        for j,r in enumerate(result['by_activation']):
            np.testing.assert_allclose(r['stats'][k]['all'],other['rows'][-1][j]['scores'][k]['all'],atol=1.e-12)
    assert len(result['real']['reversals'])==6
    result.update(cpu=process_time()-start,desk_sha=other['desk_sha'],
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['real']['n'])
    for k,v in result['real']['stats'].items():
        print(k,v,result['sim']['stats'][k]['all'])
    print(result['cpu'])


if __name__=='__main__':
    main()
