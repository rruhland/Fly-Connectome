"""CL1847. Keep source controls external to the learner."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import travel_attention_score as s, trust_receipt as motor
from .travel_attention_score import old,model,timing,util

ROOT = Path('artifacts/cl1847_trust_receipt')
REFERENCE = s.ROOT/'results.json.gz'
DOMAINS = ('table','bounce','desk','extra')
ROLES = ('speed','absolute','prior','learn','own_quality','isolated','own_motion','fixed','no_bounce')


def streams(files):
    raw = old.logs.recorded()
    data = list(timing.adjust(list(old.streams(files,raw)),timing.split(),True,True))
    data.extend(timing.score.extra(files))
    return data,{old.logs.SOURCE:sha256(raw.encode()).hexdigest()}


def compare(x, q, group, kind, stores):
    active,local,quality,fixed,without = stores
    a = active.read(x)
    b = local.read(x)
    c = fixed.read(x)
    d = without.read(x)
    options = [a,a,a,a,a,b,b,c,d]
    w = [0.,1.,a.prior,active.fraction(a),quality.fraction(a),local.fraction(b),
         active.fraction(b),fixed.fraction(c),without.fraction(d)]
    evidence = [(active,a),(local,b),(quality,a)]
    if group<2:
        evidence.append((fixed,c))
    if kind!='bounce':
        evidence.append((without,d))
    return (q.copy(),x,evidence),np.array(w),np.array([v.blend(r) for v,r in zip(options,w,strict=True)])


def replay(data,reference):
    store = motor.Store()
    fixed = motor.Store()
    without = motor.Store()
    origins = {k:(motor.Store(),motor.Store()) for k in DOMAINS[:-1]}
    rows = []
    for m,(g,kind,j,key,u,q) in enumerate(data):
        state = motor.History()
        local,quality = origins['bounce' if kind=='extra' else kind]
        queue = []
        stores = (store,local,quality,fixed,without)
        for i,pos in enumerate(q/old.STEP):
            if i>=2:
                start,x,evidence = queue.pop(0)
                y = pos-start
                for memory,item in evidence:
                    memory.add(x,item,y)
                row = rows[-2] if i<len(q)-1 else rows[-1]
                assert (row['m'],row['i'])==(m,i-2)
                row['y'] = y
                if kind!='extra':
                    r = reference[len(rows)-(2 if i<len(q)-1 else 1)]
                    assert (r['m'],r['i'],r['kind'])==(m,i-2,kind)
                    np.testing.assert_allclose(r['target'],y,atol=1.e-8,rtol=0.)
                    np.testing.assert_allclose(r['predictions']['absolute'],row['p'][1],atol=1.e-7,rtol=0.,
                                               err_msg=str((m,i-2,kind)))
            if i<len(q)-2:
                x = motor.extract(state,u[i]/old.STEP,pos)
                inputs,w,p = compare(x,pos,g,kind,stores)
                queue.append(inputs)
                rows.append(dict(g=g,kind=kind,j=j,m=m,key=key,i=i,p=p,w=w))
        assert not queue
    return rows


def summarize(rows):
    out = {}
    for k in DOMAINS:
        movements = {}
        for r in rows:
            if r['kind']==k:
                movements.setdefault(r['m'],[]).append(r)
        summary = {}
        batches = list(movements.values())
        for part,groups in [('initial',batches[:1]),('late',[b for b in batches if b[0]['g']>=2]),
                            ('back',[b for b in batches if b[0]['g'] and not b[0]['j']]),('all',batches)]:
            if not groups:
                continue
            y = [np.abs(np.stack([np.asarray(t['p'])-t['y'] for t in group])).mean(-1)
                 for group in groups]
            a = np.stack([v[:5].mean(0) for v in y])
            benefit = a-a[:,ROLES.index('learn'),None]
            maps = dict(first=np.mean([v[0] for v in y],0),early=a.mean(0),worst=a.max(0),
                        full=np.mean([v.mean(0) for v in y],0),
                        reliance=np.mean([np.mean([r['w'] for r in b[:5]],0) for b in groups],0))
            if len(groups)>1:
                maps['omit'] = (benefit.sum(0)-benefit.max(0))/(len(groups)-1)
            summary[part] = dict(n=len(groups),**{name:dict(zip(ROLES,v,strict=True)) for name,v in maps.items()})
        out[k] = summary
    return out


def inputs():
    p = old.past
    return [Path(__file__),ROOT/'PROTOCOL.md',REFERENCE,p.data.TRIALS,p.data.OLD,
            *(Path(v.__file__) for v in (s,motor,model,timing,timing.score,old,old.logs,p,p.data,old.simulation))]


def write(path,d):
    b = json.dumps(d,allow_nan=False,separators=(',',':'),
                   default=lambda v:v.tolist()).encode()
    with path.open('xb') as f:
        f.write(gzip.compress(b,mtime=0))


def main():
    files = inputs()
    data,keys = streams(files)
    ref = json.loads(gzip.decompress(REFERENCE.read_bytes()))['panels']['counts']['rows']
    rows = replay(data,ref)
    stats = summarize(rows)
    print(ROLES)
    for k,o in stats.items():
        for part in ('initial','late'):
            print(k,part,[round(v,3) for v in o[part]['early'].values()],flush=True)
    write(ROOT/'results.json.gz',dict(pins=util.pins(files)|keys,cpu=process_time(),
                                        roles=ROLES,rows=rows,stats=stats))


if __name__=='__main__':
    main()
