"""CL1842 retrospective. Give motion continuation weight when recall is unsupported."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import travel_attention_score as s
from .travel_attention_score import ROOT,old,util,model,timing


def estimate(d,ok,y,scale,current):
    ix,w = model.weights(np.where(ok,d,np.inf))
    mass = np.sum((.05+np.maximum(0.,d[ix]))**-2)
    share = mass/(mass+.30**-2)
    out = np.zeros(3) if not len(ix) else w@(y[ix]*scale[ix,None])
    return out,share,share*out+(1.-share)*current,ix,w


def run(meta,prior):
    x,a,c,y,m,k,t = [np.array([row[v] for row in meta]) for v in ('x','a','c','y','m','kind','i')]
    out = []
    for j,row in enumerate(meta):
        p = prior[j]
        assert p['m']==m[j] and p['i']==t[j] and p['kind']==k[j]
        available = (m[:j]<m[j])|(t[:j]+2<=t[j])
        other = np.sum((c[j]-c[:j])**2,axis=1)
        args = {}
        for flavor in ('shared','absolute'):
            if flavor=='shared':
                dist = other+np.sum((x[j]/a[j]-x[:j]/a[:j,None])**2,axis=1)
                scale = np.clip(a[j]/a[:j],.25,4.)
            else:
                dist = other+np.sum(((x[j]-x[:j])/12.)**2,axis=1)
                scale = np.ones(j)
            previous = 2*x[j,9:12]
            raw,mass,new,ix,w = estimate(dist,available,y[:j],scale,previous)
            _,_,local,_,_ = estimate(dist,available&(k[:j]==k[j]),y[:j],scale,previous)
            np.testing.assert_allclose(raw,p['predictions'][flavor],atol=1.e-7,rtol=0.)
            by = {v:float(w[k[ix]==v].sum()*mass) for v in s.DOMAINS}
            losses = {name:float(abs(q-y[j]).mean()) for name,q in
                      dict(raw=raw,prior=new,stationary=mass*raw,isolated=local).items()}
            args[flavor] = dict(mass=mass,by=by,errors=losses)
            if not t[j]:
                args[flavor]['prediction'] = new
        out.append(dict(kind=k[j],m=int(m[j]),t=int(t[j]),g=row['g'],**args))
    return out


def summary(rows):
    out = {}
    for kind in s.DOMAINS:
        group = [r for r in rows if r['kind']==kind]
        out[kind] = {}
        for part,v in [('initial',[r for r in group if r['m']==group[0]['m']]),
                       ('late',[r for r in group if r['g']>=2])]:
            stats = {}
            for mode in ('shared','absolute'):
                keys = ('raw','prior','stationary','isolated')
                motions = {}
                for r in v:
                    motions.setdefault(r['m'],[]).append([r[mode]['errors'][k] for k in keys])
                early = np.array([np.mean(tape[:5],axis=0) for tape in motions.values()])
                stats[mode] = dict(first=v[0][mode],mae=dict(zip(keys,early.mean(0),strict=True)),
                                   worst=dict(zip(keys,early.max(0),strict=True)),
                                   fraction={k:np.mean([q[mode]['by'][k] for q in v if q['t']<5])
                                             for k in s.DOMAINS})
            out[kind][part] = stats
    return out


def main():
    files = [Path(__file__),ROOT/'SUPPORT.md',Path(s.__file__),ROOT/'results.json.gz',
             Path(model.__file__),Path(timing.__file__),Path(old.__file__)]
    raw = old.logs.recorded()
    data = timing.adjust(list(old.streams(files,raw)),timing.split(),True,True)
    prior = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))['panels']['counts']['rows']
    meta = s.records(data)
    assert len(prior)==len(meta)
    rows = run(meta,prior)
    stats = summary(rows)
    for k,parts in stats.items():
        for name,batch in parts.items():
            print(k,name,[list(q['mae'].values()) for q in batch.values()])
    d = dict(rows=rows,stats=stats,cpu=process_time(),
             pins=util.pins(files)|{old.logs.SOURCE:sha256(raw.encode()).hexdigest()})
    with (ROOT/'support.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(d,allow_nan=False,separators=(',',':'),
                                         default=lambda a:a.tolist()).encode(),mtime=0))


if __name__=='__main__':
    main()
