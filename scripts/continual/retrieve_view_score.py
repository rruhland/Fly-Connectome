"""CL999. Replay nearest-measurement retrieval in a continuous session."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

import numpy as np

from . import session_play_score as prior, retrieve_view as run
from .retrieve_view import ROOT,ROLES,play
from .session_play_score import load,score,full,sim,paired


def predict(history,r,model):
    def energy(x,k):
        p = np.array(model[k]['precision'])
        return np.einsum('i,ij,j',x,p,x)-np.linalg.slogdet(p)[1]
    candidates = []
    for i,h in enumerate(history):
        y = h['lesson']['adjusted']
        if y is None or not h['x'] or not r['x']:
            continue
        d = np.subtract(r['x'],h['x'])
        dist = energy(d,'local')
        if dist>energy(d,'other'):
            continue
        rank = dict(nearest=(dist,i),recent=(-i,),farthest=(-dist,-i))[r['role']]
        label = y-sum(h['prefix']['prep'][-1]['issued'])
        candidates.append((rank,i,label+float(d@model['slope'])))
    _,i,y = min(candidates,default=(None,None,0.))
    return dict(estimate=y,source=i)


def verify(g):
    start = process_time()
    with patch.multiple(play,ROOT=ROOT,Calibration=run.Memory):
        records,_ = prior.verify(g,ROLES,predict)
    # Matched movement windows also for separately archived CL998 controllers.
    rows = sim.play.read(run.path(g))
    old = sim.play.read(play.path(g))
    grid = {(r['role'],r['offer']):r for r in rows+old}
    for k in ROLES:
        assert grid[k,0]['trace']==grid['filter',0]['trace']
    extra = {}
    for k,m,h in records:
        if k!='nearest' or h is None or not m['offer']:
            continue
        j = m['offer']
        for label in ('filter','relay'):
            a,b = [paired.extract(grid[u,j]) for u in (k,label)]
            n = min(len(a),len(b))
            if n:
                m['windows'][label] = paired.measure(a[:n],'measured')
                extra[label,m['seed']] = paired.measure(b[:n],'measured')
    return records,extra,process_time()-start


def grade(groups,waits,holds):
    def section(ix):
        rows = {k:[r for r in v if r['offer'] in ix] for k,v in groups.items()}
        scores = {k:dict(full.summary(v),tilt=mean(abs(r['recovery']['blade']['tilt']) for r in v))
                  for k,v in rows.items()}
        return dict(scores=scores,changes={k:full.compare(rows['nearest'],v,full.strongest(rows['nearest']+v))
                             for k,v in rows.items() if k!='nearest'})
    parts = {k:section(ix) for k,ix in dict(later=range(1,6),changed=[2,3],back=[4,5],first_back=[4]).items()}
    flags = {k:[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']] for k,v in groups.items()}
    checks,motion = {},{}
    for u,d in parts['later']['changes'].items():
        def matched(k):
            key = u if k in ROLES else 'nearest'
            rows = [r['windows'][key] for r in groups[k] if key in r['windows']]
            return paired.totals([r.get('measured',r) for r in rows])
        a,b = matched('nearest'),matched(u)
        assert a['seconds']==b['seconds']
        motion[u] = dict(nearest=a,other=b)
        q = parts['back']['changes'][u]
        miss = [r['seed'] for r,s in zip(groups['nearest'],groups[u],strict=True)
                if r['gate'] is None and s['gate'] is not None]
        checks[u] = dict(restore=q['pair']['net']>=2 and q['active']['drop_best']>0,
                         maintain=all(d[k]['net']>=0 for k in ('pair','triple','active')),
                         advantage=d['pair']['net']>0 and d['active']['drop_best']>0,
                         motion=all(a[k]<=1.1*b[k] for k in ('turns','jerk')),new_misses=miss,
                         permission=not miss and not any(r['write'] is not None and r['write']<0
                                                         for r in groups['nearest']+groups[u])
                         and not any(r['allowed'] or r['wrote'] for r in waits['nearest']+waits[u]))
    return dict(parts=parts,motion=motion,flags=flags,checks=checks,
                settle=score.audit.comparison.paired_holds(holds,{k:groups[k] for k in ROLES}))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,play,prior,paired,score,full)]}
    old = load(play.ROOT/'results.json',files)
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,extra,cpu = [],{},0.
    with ProcessPoolExecutor(4) as pool:
        for records,other,elapsed in pool.map(verify,range(4)):
            cpu += elapsed
            extra.update(other)
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
    for k in ('relay','filter'):
        groups[k] = old['groups'][k]
        waits[k] = old['waits'][k]
        for r in groups[k]:
            if (k,r['seed']) in extra:
                r['windows']['nearest'] = extra[k,r['seed']]
    assert all(len(v)==24 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['flags'],result['cpu'])
    for name,v in result['parts'].items():
        print(name,[(k,r['pair'],r['triple'],r['all_active'],r['misses'],round(r['tilt'],2))
                    for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
