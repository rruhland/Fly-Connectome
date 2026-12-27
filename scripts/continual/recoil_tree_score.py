"""CL1807. Interleaved public movements followed by changed simulated bounce arms."""
import copy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import recoil_tree as model,recoil_risk_score as past,side_realism as util
from .recoil_risk_score import old

ROOT = Path('artifacts/cl1807_recoil_tree')
LAST = ROOT.parent/'cl1794_side_play/moving'
DOMAINS = past.model.DOMAINS


def extra(files):
    for i in range(24):
        p = LAST/f'prior-{i}.json.gz'
        files.append(p)
        r, = json.loads(gzip.decompress(p.read_bytes()))
        j = next(k for k,t in enumerate(r['trace']) if t['started'])
        q = np.array([t['measured'][1:4] for t in r['trace'][j:]])
        u = np.array([t['issued'][1:4] for t in r['trace'][j-1:-1]])
        yield 4+i//4,'extra',i%4,r['seed'],np.diff(u,axis=0),np.rint(q/old.STEP)*old.STEP


def replay(data,reference):
    M = model.Memory
    domains = {k:M() for k in DOMAINS}
    memories = dict(shared=M(),fixed=M(),no_body=M(5),no_peer=M(1))
    for k in DOMAINS:
        memories['delete_'+k] = M()
    records = []
    for g,kind,j,key,du,q in data:
        if kind=='extra' and 'at_change' not in memories:
            memories['at_change'] = copy.deepcopy(memories['shared'])
            memories['fresh'] = M()
        memories['reset'] = M()
        memories['own'] = domains['bounce' if kind=='extra' else kind]
        motion = model.Motion()
        pending = []
        for t,pos in enumerate(q):
            delta = motion.observe(pos/old.STEP)
            for a,s,x,est in pending:
                event = int(delta[a]*s<=-2)
                for role,m in memories.items():
                    if role=='at_change' or (role=='fixed' and g>=2) or role=='delete_'+kind:
                        continue
                    m.value(x,event)
                if kind!='extra':
                    r = next(reference)
                    assert (g,kind,j,t,a,x[:5],event)==(r['g'],r['kind'],r['j'],r['t'],
                                r['axis'],tuple(r['features']),r['event'])
                    est['pooled_risk'] = r['p']['pooled']
                    if 'local' in r['p']:
                        est['local'] = r['p']['local']
                records.append(dict(g=g,kind=kind,j=j,key=key,t=t,axis=a,features=x,
                               event=event,p=est,held=bool((du[t-1]==0).all())))
            if t<len(du):
                pending = []
                for a,s,x in motion.features(du[t]/old.STEP):
                    est = {role:m.value(x) for role,m in memories.items()}
                    est['exchange'] = memories['shared'].value((*x[:-1],1-x[-1]))
                    pending.append((a,s,x,est))
    assert next(reference,None) is None
    return records


def summarize(rows):
    d = {}
    for k in (*DOMAINS,'extra'):
        batch = [r for r in rows if r['kind']==k]
        late = [r for r in batch if r['g']>=2]
        start = min(r['g'] for r in batch)
        parts = dict(all=batch,late=late,held=[r for r in late if r['held']],
                     first=[r for r in batch if r['g']==start and not r['j']],
                     changed=[r for r in batch if r['g']>start and not r['j']],
                     later=[r for r in batch if r['j']])
        stat = d[k] = {n:past.group(v) for n,v in parts.items()}
        stat['cycles'] = {g:past.group([r for r in batch if r['g']==g]) for g in sorted({r['g'] for r in batch})}
        stat['response'] = [sum(r['features'][-1]==v for r in late) for v in (0,1)]
        here = stat['late']
        back = stat['changed']
        def wins(ctrl):
            return (here['shared']['brier']<here[ctrl]['brier'] and here['shared']['ap']>=here[ctrl]['ap'])
        stat['transfer'] = {source:all(wins(r) for r in ('own','delete_'+source,'reset'))
                         and back['shared']['brier']<=back['own']['brier']
                         for source in DOMAINS if source!=k}
    return d


def main():
    start = process_time()
    baseline = past.ROOT/'results.json.gz'
    files = [Path(__file__),ROOT/'PROTOCOL.md',baseline,old.past.data.TRIALS,old.past.data.OLD,
        *[Path(m.__file__) for m in (model,past,past.model,old,old.logs,old.simulation,
              old.source,old.past,old.past.data,util)]]
    b = json.loads(gzip.decompress(baseline.read_bytes()))
    assert util.pins(list(map(Path,b['pins'])))==b['pins']
    raw = old.logs.recorded()
    assert sha256(raw.encode()).hexdigest()==b['git'][old.logs.SOURCE]
    data = list(old.streams(files,raw))+list(extra(files))
    rows = replay(data,iter(b['rows']))
    stats = summarize(rows)
    for k,v in stats.items():
        print(k,v['response'],v['transfer'],flush=True)
        for name,r in v['late'].items():
            if isinstance(r,dict):
                print(name,*[round(r[u],5) for u in ('brier','ap','tp','fp')])
    out = dict(stats=stats,rows=rows,cpu=process_time()-start,pins=util.pins(files),git=b['git'])
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    main()
