"""CL1240. Matched commanded reversals on Desk 65 and simulated drops."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import turn_travel as travel,opening_replay,cross_axis
from .turn_travel import arm,LEVER

ROOT = Path('artifacts/cl1240_turn_travel')
PARTS = sorted(Path('artifacts/cl1238_compact_transfer').glob('part-*.json.gz'))


def simulated(part):
    drops = [r for r in json.load(gzip.open(part)) if r['role']=='reference' and r['offer']<8]
    assert [r['offer'] for r in drops]==list(range(8))
    for r in drops:
        tape = r['trace']
        u = np.array([t['issued'][1:4] for t in tape])
        q = np.array([t['encoder'] for t in tape])
        assert np.all(u[0]==r['prefix']['origin'][1:4])
        yield r['offer'],u-u[0],q-q[0]


def score(group,tapes,skip=0):
    model = travel.Model()
    for j,(key,u,q) in enumerate(tapes):
        forecast = model.follow(u,q)
        if j<skip:
            continue
        for i,kind,d in travel.windows(u):
            row = dict(group=group or key,id=key,i=i,kind=kind,d=d)
            if i+3<len(q):
                actual = q[i+1:i+4]-q[i]
                pred = {k:np.array([a[i] for a in v]) for k,v in forecast.items()}
                pred['still'] = np.zeros_like(actual)
                row.update(actual=actual.tolist(),errors={k:(p-actual).tolist() for k,p in pred.items()})
            yield row


def summary(rows,kind='turn'):
    selected = [r for r in rows if r['kind']==kind]
    seen = [r for r in selected if 'actual' in r]
    result = dict(n=len(seen),incomplete=len(selected)-len(seen))
    if not seen:
        return result
    observed = np.array([r['actual'] for r in seen])@LEVER
    direction = np.array([r['d'] for r in seen])
    onward = observed[:,0]*direction<-.5
    result['continued'] = int(onward.sum())
    losses = {}
    for k in seen[0]['errors']:
        e = np.array([r['errors'][k] for r in seen])
        dy = e@LEVER
        losses[k] = abs(dy).mean(axis=1)
        called = (observed[:,0]+dy[:,0])*direction<-.5
        result[k] = dict(mae=float(abs(dy).mean()),steps=abs(dy).mean(axis=0).tolist(),
                         axes=abs(e).mean(axis=(0,1)).tolist(),
                         correct=int((onward & called).sum()),false=int((~onward & called).sum()))
    groups = np.array([r['group'] for r in seen])
    for k in ('full','commands'):
        gain = losses[k]-losses['state']
        mean = {str(g):float(gain[groups==g].mean()) for g in np.unique(groups)}
        best = max(np.unique(groups),key=lambda g:gain[groups==g].sum())
        keep = groups!=best
        result[k].update(gain=mean,drop=str(best),outside=float(gain[keep].mean()/losses[k][keep].mean())
                         if keep.any() and losses[k][keep].sum() else None)
    return result


def main():
    start = process_time()
    raw = arm.logs.recorded()
    tapes = [(k,np.array([u for _,u,q in t]),np.array([q for _,u,q in t]))
             for k,t in arm.logs.read(StringIO(raw))]
    assert [int(k) for k,_,_ in tapes]==list(range(41,59)) and len(PARTS)==4
    real = list(score(None,tapes,10))
    cold = list(score(None,tapes[10:]))
    sim = [row for p in PARTS for row in score(p.stem,simulated(p))]
    sets = dict(real=real,reset=cold,sim=sim,first=[r for r in sim if not r['id']],
                later=[r for r in sim if r['id']])
    stats = {name:{k:summary(v,k) for k in ('turn','hold')} for name,v in sets.items()}
    files = {Path(__file__),Path(travel.__file__),Path(arm.logs.__file__),Path(cross_axis.__file__),
             Path(arm.__file__),Path(opening_replay.__file__),arm.PRIOR,ROOT/'PROTOCOL.md',*PARTS}
    out = dict(stats=stats,real=real,reset=cold,sim=sim,source=arm.logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
               cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    for name,s in stats.items():
        for kind,v in s.items():
            print(name,kind,v['n'],v['incomplete'],*[round(v[k]['mae'],3) for k in
                ('still','frozen','opening','full','commands','state')],v['full']['outside'],v['commands']['outside'])
    print(out['cpu'])


if __name__=='__main__':
    main()
