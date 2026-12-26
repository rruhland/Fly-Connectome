"""CL1202. Compare original and re-evaluated errors on earlier movements."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import body_diversity as body,table_receipts as receipts,frame_play as panel
from .motion_neighbors_score import trial,turns,tool,span
from .cross_axis import Response,STEP

ROOT = Path('artifacts/cl1202_error_transfer')
ROLES = ('linear','original','current','opposite','frozen','fresh')


def simulated(u,index):
    # Table-derived response family of CL952. The learner sees only q and u.
    x = span.design(u)
    dq = np.einsum('tak,ak->ta',x,body.responses(index,True))
    return np.rint(dq.cumsum(0)/STEP)*STEP


def table():
    games = body.sim.play.read(body.source.DONOR)['games']
    out = []
    for i,g in enumerate(games):
        for p in g['points']:
            delta = np.rint(receipts.current(p).mean(axis=-1)*body.source.RATIO/STEP)*STEP
            u = np.vstack([delta.cumsum(0),delta.sum(axis=0)])
            out.append((simulated(u,i),u))
    return out


def intervals(q,u):
    keys,x = trial.keys(q,u).reshape(len(q)-1,-1),span.design(u)[1:]
    for key,taps,y in zip(keys,x,np.diff(q,axis=0),strict=True):
        yield key,taps,y


class Lookup:
    def __init__(self,rows):
        self.split = len(rows)
        self.rows = list(rows)

    def read(self,key,model,mode):
        if mode=='linear':
            return np.zeros(3)
        if mode not in ROLES:
            raise ValueError(mode)
        eligible = self.rows
        if mode=='frozen':
            eligible = eligible[:self.split]
        elif mode=='fresh':
            eligible = eligible[self.split:]
        if not eligible:
            return np.zeros(3)
        diff = np.stack([r[0] for r in eligible])-key
        dist = np.einsum('ij,ij->i',diff,diff)
        idx = np.argsort(dist,kind='stable')[:3]
        weights = 1/(STEP**2+dist[idx])
        selected = [eligible[j] for j in idx]
        err = np.stack([y-(p if mode=='original' else model.predict(x)) for _,x,y,p in selected])
        return np.average(err,axis=0,weights=weights)*(-1 if mode=='opposite' else 1)


def model(generic=False):
    state = body.prior(json.loads(tool.PRIOR.read_text()),'cold' if generic else 'broad')
    return Response(state,'ordinary')


def library(samples,count,generic=False):
    m,rows = model(generic),[]
    for q,u in samples:
        for key,x,y in intervals(q,u):
            rows.append((key,x,y,m.predict(x)))
            m.update(x,y)
    if rows:
        assert len(rows)>=count
        rows = [rows[i] for i in np.linspace(0,len(rows)-1,count,dtype=int)]
    return rows,m


def replay(source,count,test,warm=False,generic=False):
    archive,practice = library(source,count,generic)
    memory = Lookup(archive)
    motor = practice if warm else model(generic)
    forecasts = {k:[] for k in ROLES}
    for name,times,q,u in test:
        steps = {k:[] for k in ROLES}
        for stamp,(key,x,y) in zip(times[1:],intervals(q,u),strict=True):
            p = motor.predict(x)
            for k in ROLES:
                estimate = p+memory.read(key,motor,k)
                steps[k].append(dict(at=stamp,held=not x[:,0].any(),change=y.tolist(),prediction=estimate.tolist()))
            memory.rows.append((key,x,y,p))
            motor.update(x,y)
        for k in ROLES:
            forecasts[k].extend(turns.events(name,steps[k]))
    scores = {}
    for k,v in forecasts.items():
        s = turns.summary(v)
        s['series'] = [turns.summary([r for r in v if r['id']==n])['all']['mae'] for n,*_ in test]
        scores[k] = s
    return scores


def contrast(a,b):
    v = np.subtract(b['series'][1:],a['series'][1:])
    return dict(first=b['series'][0]-a['series'][0],later_omit=float(np.sort(v)[:-1].mean()),
                overall=b['all']['mae']-a['all']['mae'],early=b['early']['mae']-a['early']['mae'],
                turns=a['all']['correct']>=b['all']['correct'] and a['all']['false']<=b['all']['false'])


def main():
    start = process_time()
    sources = [ROOT.parent/p/'results.json' for p in ('cl1196_motion_neighbors','cl1199_frame_play')]
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.source.DONOR,*sources,
             *[Path(m.__file__) for m in (body,receipts,body.source)]}
    for p in sources:
        files.update(map(Path,json.loads(p.read_text())['pins']))
    records = []
    for name,tape in tool.logs.read(StringIO(tool.logs.recorded())):
        times,u,q = map(np.asarray,zip(*tape,strict=True))
        records.append((name,times,q,u))
    train = [(q,u) for _,_,q,u in records[:10]]
    count = sum(len(q)-1 for q,u in train)
    artificial = [(simulated(u,i),u) for i,(_,u) in enumerate(train)]
    bounce = []
    for g in range(4):
        rows = [r for r in body.sim.play.read(panel.path(g)) if r['role']=='guided']
        bounce.append(span.data(rows)[:2])
    tasks = dict(none=([],False,False),physical=(train,False,False),matched=(artificial,False,False),
                 table=(table(),False,False),bounce=(bounce,False,False),carry=(train,True,False),
                 generic=(train,True,True),cold=([],False,True))
    results = {}
    for name,(donor,warm,generic) in tasks.items():
        scores = replay(donor,count,records[10:],warm,generic)
        for k in ('fresh','frozen','original','current'):
            s = scores[k]
            print(name,k,[round(s[x]['mae'],5) for x in ('all','early','held','turns')],
                  round(s['series'][0],5),s['all']['correct'],s['all']['false'])
        tests = {k:contrast(scores['current'],scores[k]) for k in ROLES if k!='current'}
        passed = {k:min(t['overall'],t['early'],t['later_omit'])>0 and t['turns'] for k,t in tests.items()}
        results[name] = dict(samples=sum(len(q)-1 for q,u in donor),scores=scores,checks=tests,passed=passed)
    reference = json.loads(sources[0].read_text())['scores']['desk']
    for name,k in [('linear','linear'),('original','residual')]:
        for section in ('all','held','early','turns'):
            a = results['carry']['scores'][name][section]
            b = reference[k][section]
            assert abs(a['mae']-b['mae'])<1.e-10 and a['correct']==b['correct'] and a['false']==b['false']
    for name in ('table','matched','physical','bounce'):
        assert results[name]['scores']['fresh']==results['none']['scores']['current']
    report = dict(count=count,results=results,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    print(count,report['cpu'])


if __name__=='__main__':
    main()
