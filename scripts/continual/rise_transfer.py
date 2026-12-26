"""CL1373. Earlier recorded simulated policies, no fitting."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import motion_novelty_score as prior
from .motion_novelty_score import ready,arc,study

ROOT = Path('artifacts/cl1373_rise_transfer')
SOURCES = {1094:['carry'],1096:['carry'],1164:['wide'],1188:['lower','higher'],
           1199:['guided','fixed'],1214:['lift','balance'],1229:['recent'],
           1236:['continual'],1253:['balanced'],1276:['local']}


def replay(job):
    start = process_time()
    path,roles = job
    bank = json.loads(study.BANK.read_text())
    with gzip.open(path) as f:
        raw = json.load(f)
    groups = {}
    for role in roles:
        data = []
        for r in raw:
            if r['role']!=role or r['offer']>=8:
                continue
            x = ready.simulated(r)
            obs = study.read(*arc.report.native(x))
            row = dict(seed=r['seed'],offer=r['offer'],level=r['level'])
            if len(r['contacts'])>=2:
                hit = r['contacts'][1]
                row['actual'] = hit['rise']*1000
                if obs:
                    row.update(rise=row['actual'],lead=1000*(hit['time']+100-x['active'])-obs['at'])
            data.append((obs,row))
        assert len(data)==8
        groups[role] = prior.replay(data,bank)
    return groups,process_time()-start


def contrast(a,b):
    result = dict(n=len(a),no_contact=0,small=0,missing=0,scored=0,correct={})
    for l,r in zip(a,b,strict=True):
        assert l['seed']==r['seed']
        if 'actual' not in l or 'actual' not in r:
            result['no_contact'] += 1
            continue
        delta = l['actual']-r['actual']
        if abs(delta)<=5:
            result['small'] += 1
            continue
        if min(l.get('lead',0),r.get('lead',0))<=0:
            result['missing'] += 1
            continue
        result['scored'] += 1
        for k,y in l['forecast'].items():
            v = result['correct'].setdefault(k,[0,0,0])
            margin = (y-r['forecast'][k])*delta
            v[0 if margin>0 else 1 if margin<0 else 2] += 1
    return result


def main():
    start = process_time()
    src = prior.ROOT/'results.json'
    files = {src,Path(__file__),ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins'])}
    tasks = {}
    for n,roles in SOURCES.items():
        for g in range(4):
            path, = ROOT.parent.glob(f'cl{n}_*/part-{g}.json.gz')
            files.add(path)
            tasks[n,g] = path,roles
    with ProcessPoolExecutor(4) as pool:
        data,cpu = zip(*pool.map(replay,tasks.values()))
    results = dict(zip(tasks,data,strict=True))
    groups = {f'{n}_{k}':sum((results[n,g][k] for g in range(4)),[])
              for n,roles in SOURCES.items() for k in roles}
    contrasts = {n:contrast(*(groups[f'{n}_{role}'] for role in SOURCES[n])) for n in (1199,1214)}
    stats = {}
    for name,rows in dict(groups,all=sum(groups.values(),[])).items():
        sets = dict(all=rows,first=[r for r in rows if not r['n']],later=[r for r in rows if r['n']],
                    early=[r for r in rows if r.get('lead',0)>=100])
        s = stats[name] = {k:prior.report(v,'rise') for k,v in sets.items()}
        s['contacts'] = sum('actual' in r for r in rows)
        active = s['all']
        print(name,s['contacts'],active['n'],round(active['transfer'] or 0,2),
              [round(active['mae'][k],2) for k in ('frozen','mean','local','novelty','pooled','adapt')],flush=True)
    d = dict(groups=groups,stats=stats,contrasts=contrasts,cpu=process_time()-start+sum(cpu),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(contrasts,d['cpu'])


if __name__=='__main__':
    main()
