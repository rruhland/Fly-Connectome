"""CL1806. Causal replay, controls across tasks and comparisons to archived estimates."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import recoil_risk as model, recorded_reentry as old, side_realism as util

ROOT = Path('artifacts/cl1806_recoil_risk')
BASE = ROOT.parent/'cl1595_brake_distance/results.json.gz'


def replay(data,base):
    learner = model.Memory()
    rows = []
    for g,kind,j,key,du,q in data:
        assert len(q)==len(du)+1
        learner.start(kind,g<2)
        for t,v in enumerate(q):
            for x in learner.read(v/old.STEP):
                r = dict(g=g,kind=kind,j=j,key=key,t=t,**x)
                if kind=='desk' and g>=2:
                    b = base.pop((key,t,x['axis']))
                    assert x['held']==b['held'] and x['event']==b['turn']
                    assert x['previous']==round(b['previous']) and x['received']==round(b['change'])
                    r['p']['local'] = b['predictions']['base'][1]
                rows.append(r)
            if t<len(du):
                learner.forecast(du[t]/old.STEP)
    assert not base
    return rows


def metrics(y,p):
    y,p = np.asarray(y,int),np.asarray(p,float)
    assert y.shape==p.shape and ((0.<=p)&(p<=1.)).all()
    order = np.argsort(-p)
    ends = np.r_[p[order][:-1]!=p[order][1:],True]
    tp = np.cumsum(y[order])[ends]
    precision = tp/np.arange(1,len(y)+1)[ends]
    ap = np.diff(np.r_[0,tp])@precision/max(1,y.sum())
    call = p>=.5
    return dict(brier=float(np.mean((p-y)**2)),ap=float(ap) if y.sum() else None,
                tp=int(y@call),fp=int((1-y)@call),max_false=float(p[y==0].max()) if (y==0).any() else None)


def group(rows):
    if not rows:
        return dict(n=0,events=0)
    y = [r['event'] for r in rows]
    return dict(n=len(rows),events=sum(y),**{k:metrics(y,[r['p'][k] for r in rows])
            for k in sorted(set.intersection(*(set(r['p']) for r in rows)))})


def summary(rows):
    result = {}
    for kind in model.DOMAINS:
        batch = [r for r in rows if r['kind']==kind]
        late = [r for r in batch if r['g']>=2]
        stats = result[kind] = dict(all=group(batch),late=group(late),
                    held=group([r for r in late if r['held']]),
                    back=group([r for r in batch if r['g'] and r['j']==0]))
        stats['movement'] = {f"{g}-{j}":group([r for r in batch if r['g']==g and r['j']==j])
                             for g,j in sorted({(r['g'],r['j']) for r in batch})}
        d = stats['late']
        stats['transfer'] = {k:all(d[k]['brier']<d[c]['brier'] and d[k]['ap']>=d[c]['ap']
                       for c in ('separate','no_axis','no_peer')) for k in ('pooled','joint','motion')}
        if kind=='desk':
            stats['passes'] = {}
            for k in model.ROLES:
                h = stats['held'][k]
                calls = {r['key'] for r in late if r['held'] and r['event'] and r['p'][k]>=.5}
                stats['passes'][k] = (len(calls)>=2 and h['fp']<=1 and all(
                    d[k]['brier']<d[c]['brier'] and d[k]['ap']>d[c]['ap'] for c in ('local','fixed','reset')))
    return result


def main():
    start = process_time()
    files = [Path(__file__),ROOT/'PROTOCOL.md',BASE,old.past.data.TRIALS,old.past.data.OLD,
             old.ROOT/'results.json.gz',*[Path(m.__file__) for m in (model,old,old.logs,old.simulation,
               old.source,old.past,old.past.data,util)]]
    src = json.loads(gzip.decompress(BASE.read_bytes()))
    base = {(r['id'],r['t'],r['axis']):r for r in src['rows'] if r['eligible']}
    assert len(base)==181
    raw = old.logs.recorded()
    digest = sha256(raw.encode()).hexdigest()
    assert src['pins'][old.logs.SOURCE]==digest
    data = list(old.streams(files,raw))
    assert len(data)==270
    rows = replay(data,base)
    stats = summary(rows)
    for k,v in stats.items():
        print(k,v['late']['n'],v['late']['events'],v['transfer'])
        for role,s in v['late'].items():
            if isinstance(s,dict):
                print(role,*[round(s[u],5) for u in ('brier','ap','tp','fp')])
    info = dict(pins=util.pins(files),git={old.logs.SOURCE:digest},stats=stats,rows=rows,cpu=process_time()-start)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(info,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    main()
