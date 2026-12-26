"""CL1603. Additional checks prompted by independent review."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import revisit_credit as job
from .revisit_credit import ROOT, src, mem


def summarize(rows,active_only):
    out = {}
    for m in job.CONTROLS:
        part = []
        for r in rows:
            if r['offer']<4 or not r['active']:
                continue
            errors = np.asarray(r['log'][m]['errors'])
            if active_only:
                k = len(r['actions']['address']['commands'])
                errors = errors[:r['stop']-r['start']-1]
                assert 0<len(errors)<k
            part.append(errors)
        x = np.concatenate(part)
        out[m] = dict(n=len(x),mae=float(x.mean()),axes=x.mean(0).tolist(),
            early=[float(np.concatenate([a[:k] for a in part]).mean()) for k in (5,6,9)])
    return out


def main():
    files = [ROOT/'results.json.gz',mem.ROOT/'results.json.gz',mem.prev.ROOT/'results.json.gz',
             Path(__file__),Path(job.__file__),Path(mem.__file__)]
    a,b,c = [json.loads(gzip.decompress(p.read_bytes()))['rows'] for p in files[:3]]
    by_case = {(r['panel'],r['seed']):r for r in c}
    weight = {}
    for x,y in zip(a,b,strict=True):
        key = x['panel'],x['seed']
        assert key==(y['panel'],y['seed'])
        r = by_case[key]
        log = r['table']['base']['logs'][0]
        x['stop'] = x['start']+len(log) if x['active'] else None
        if x['active']:
            k = x['offer']
            info = x['log']['address']
            prob = np.array(info['weights'])
            mass = prob[:,1:][:,np.array(info['keys'],int)<2].sum(1)
            weight.setdefault(k,[]).append(mass[[0,3,6,9,12]].tolist())
    summary = dict(full=summarize(a,False),active=summarize(a,True),
                   early_mass={k:np.mean(v,0).tolist() for k,v in weight.items()})
    for role in ('base','carry','snapshot','running','reset','fixed'):
        last = []
        for r in c:
            log = r['table'][role]['logs'][mem.prev.SIGNS.index(r['sign'])]
            if log:
                last.append(dict(panel=r['panel'],seed=r['seed'],peak=max(map(abs,log[-1][-3:])),
                                 tail=r['table'][role]['motion']['hold_deg']))
        summary[role] = last
        print(role,len(last),sum(x['peak']>4 for x in last),max(last,key=lambda x:x['tail']))
    print(summary['active'],summary['early_mass'])
    with (ROOT/'window.json').open('x') as f:
        json.dump(dict(stats=summary,cpu=mem.ref.job.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
