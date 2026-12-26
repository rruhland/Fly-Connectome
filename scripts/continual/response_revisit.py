"""CL1602. Predictive attention over local actuator models in repeated unseen changes."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from . import recurrent_drive as prev, matched_opening as source
from .recurrent_drive import fit, ref, brake, src, law, fork, TRAIN, STEP, audit

ROOT = Path('artifacts/cl1602_response_revisit')
MODES = ('address','pooled','local','fixed','equal','last','delete')
ARMS = ((0,1,0),(1,0,1))


class Memory:
    """One acquired model per previous attempt and a running RLS estimate."""
    def __init__(self,mode):
        self.mode = mode
        self.bank = []
        self.pool = brake.response.Profile().model
        self.cost = []

    def begin(self):
        self.local = brake.response.Profile().model
        self.last = None
        self.taps = np.zeros((3,8))
        self.errors = []
        self.weights = []
        self.key = np.zeros(1+len(self.bank))
        self.history = np.array([w for _,w in self.bank]).reshape(-1,3,8)
        self.previous = None

    def select(self):
        model = self.pool if self.mode in ('fixed','pooled') else self.local
        w = model.w.reshape(3,8)
        values = np.concatenate([w[None],self.history])
        prob = np.zeros(len(values))
        prob[0] = 1.
        if len(values)>1:
            if self.mode=='last':
                prob[-1] = 1.
            elif self.mode=='equal':
                prob.fill(1.)
            elif self.mode in ('address','delete'):
                prob = np.exp(self.key-self.key.max())
        prob /= prob.sum()
        return values,prob

    def read(self,q):
        start = process_time_ns()
        if self.last is not None:
            y = q-self.last
            error = abs(self.previous-y)/STEP
            self.errors.append((abs(self.prediction-y)).tolist())
            # Cost is in single counts. Bound the effect of a lone outlier.
            self.key -= np.minimum(error,4.).mean(1)
            if self.mode=='pooled':
                self.pool.update(self.taps,y)
            if self.mode not in ('pooled','fixed'):
                self.local.update(self.taps,y)
        self.last = q.copy()
        values,prob = self.select()
        self.weights.append(prob.tolist())
        self.mixed = np.einsum('i,ijk->jk',prob,values)
        answer = self.mixed[:,:3].sum(1)
        self.cost.append(process_time_ns()-start)
        return answer

    def accept(self,v):
        start = process_time_ns()
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = v
        values,_ = self.select()
        self.previous = (values*self.taps).sum(-1)
        self.prediction = (self.mixed*self.taps).sum(-1)
        self.cost[-1] += process_time_ns()-start

    def finish(self,key):
        keys = [i for i,w in self.bank]
        if self.last is not None and self.mode in ('address','equal','last','delete'):
            self.bank.append((key,self.local.w.copy()))
        return dict(keys=keys,errors=self.errors,weights=self.weights)


def exchange(params):
    q = np.array(params,float)
    gain = q[31:58].reshape(3,9)
    gain[:2] = (gain[:2]/gain[:2,-1,None])[::-1]*gain[:2,-1,None]
    np.testing.assert_allclose(gain[:,-1],np.asarray(params)[39:58:9],atol=1.e-10,rtol=0)
    return q


def dataset(files):
    for panel,batch,path in fit.prev.batches(files,True):
        files.append(path)
        examples = []
        for r,z in zip(batch,json.loads(gzip.decompress(path.read_bytes()))[:-1],strict=True):
            examples.append((fit.fit.episode(r,z,panel,True),z))
        yield panel,examples


def run(sim,sessions,layout,e,z,w):
    r = e['r']
    start,stop = r['start'],e['stop']
    j = r['offer']
    arm = layout[j//2]
    p = exchange(r['params']) if arm else np.array(r['params'])
    if j==4:
        # Diagnostic deletion only. The primary policy never observes a visit boundary.
        sessions['delete'].bank = [(k,a) for k,a in sessions['delete'].bank if k>=2]
    result,tapes = {},[]
    for role,session in sessions.items():
        session.begin()
        a = e['tape'].copy()
        if start is not None:
            u = v = np.zeros(3)
            for i in range(start,len(a)):
                q = STEP*np.floor(audit.archive.measured(p,a[:i])[-1,1:4]/STEP+.5)
                response = session.read(q)
                if i<stop:
                    t = z['trace'][16+i]
                    d = prev.command(t,w,u,v,e['origin'],response)
                    assert abs(d-v).max()<=(7 if t['choice']['period'] is None else 4)
                    u,v = u+d,d
                else:
                    v = np.zeros(3)
                session.accept(STEP*v)
                a[i,1:4] = u+e['origin']
            assert abs(a-e['tape']).max()<=68
            assert abs(a).max()<=34 and abs(a[:,1:4]-e['origin']).max()<=34
            assert abs(np.diff(a,axis=0)).max()<=8
        result[role] = session.finish(j)
        tapes.append(a)
    if j==0:
        assert (np.array([t for m,t in zip(sessions,tapes) if m!='fixed'])==tapes[0]).all()
        if start is not None:
            assert (np.array(tapes)[:,:start+1]==tapes[0][:start+1]).all()
    if j<4:
        np.testing.assert_array_equal(tapes[0],tapes[-1])
    data = sim(p,np.stack(tapes),law.calibration(e['panel'],p[109],2.,0.))
    scores = fit.prev.count(data,e['deadline'])
    for m,a,y,n in zip(sessions,tapes,data,scores,strict=True):
        motion = audit.motion(p,a,start,stop) if start is not None else None
        result[m].update(hits=int(n),motion=motion,commands=a[:,1:4].astype(int).tolist(),
                         contacts=y[y[:,3]>0,:5].tolist())
    return dict(layout=list(layout),arm=arm,offer=j,seed=z['seed'],group=r['group'],panel=e['panel'],
                active=start is not None,table=result)


def desk(files):
    raw = brake.response.logs.recorded()
    series = list(brake.response.logs.read(StringIO(raw)))
    assert [int(j) for j,_ in series]==list(range(41,59))
    data = {}
    for m in MODES[:-1]:
        session = Memory(m)
        rows = []
        for j,tape in series:
            session.begin()
            last = np.zeros(3)
            for stamp,u,q in tape:
                session.read(np.asarray(q))
                session.accept(np.subtract(u,last))
                last = u
            rows.append(session.finish(int(j)))
        errors = np.concatenate([r['errors'] for r in rows[10:]])
        assert errors.size==591
        data[m] = dict(rows=rows,mae=float(errors.mean()),axes=errors.mean(0).tolist())
    return data,sha256(raw.encode()).hexdigest()


def summary(rows,mode):
    points = []
    for j in range(6):
        cases = [r['table'][mode] for r in rows if r['offer']==j]
        n = [x['hits'] for x in cases]
        errors = np.concatenate([x['errors'] for x in cases if x['errors']])
        vals = [x['motion']['measured'] for x in cases if x['motion']]
        points.append(dict(hits=sum(n),pairs=sum(y>=2 for y in n),mae=float(errors.mean()),
                axes=errors.mean(0).tolist(),rapid=sum(x['rapid'] for x in vals),
                speed=float(np.median([x['speed'] for x in vals]))))
    return points


def main():
    f = TRAIN/'fit.json'
    model = json.loads(f.read_text())
    files = [Path(k) for k in model['pins']]
    assert src.pins(files)==model['pins']
    files += [f,ROOT/'PROTOCOL.md',Path(__file__),brake.response.PRIOR,
              *[Path(m.__file__) for m in (prev,prev.cross_axis,brake.active,brake.response,brake.response.logs,
                                          audit,audit.archive,audit.archive.motion)]]
    w = np.array(model['models']['free']['w'])
    rows = []
    costs = {m:[] for m in MODES}
    with law.runtime(fork) as sim:
        for panel,batch in dataset(files):
            for layout in ARMS:
                sessions = {m:Memory(m) for m in MODES}
                for e,z in batch:
                    rows.append(run(sim,sessions,layout,e,z,w))
                for m,s in sessions.items():
                    costs[m].extend(s.cost)
            print(panel,e['r']['group'],ref.job.cpu(),flush=True)
    hardware,digest = desk(files)
    stats = {m:summary(rows,m) for m in MODES}
    for m,points in stats.items():
        print(m,[s['hits'] for s in points],[round(s['mae'],4) for s in points],
              hardware.get(m,{}).get('mae'))
    cost = {k:(np.quantile(v,[.5,.99,1])/1.e6).tolist() for k,v in costs.items()}
    pins = src.pins(files)
    pins[brake.response.logs.SOURCE] = digest
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows,stats=stats,desk=hardware,pins=pins,
                  cpu=ref.job.cpu(),ms=cost),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
