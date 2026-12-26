"""CL1505. Identical motion windows across competing practice models."""
from pathlib import Path
import json
from time import process_time

import numpy as np
from . import measured_practice_trials as trials
from .measured_practice_trials import ROOT,ARMS,prior,old


def condition(rows,material):
    pairs = [dict(game=r['game'],id=r['id'],leg=r['leg'],arms=r[material]['arms']) for r in rows]
    base = prior.report(pairs,ARMS)
    stable = [dict(r,arms={k:dict(legal=all(a['wins']),contact=a['contact'])
                           for k,a in r['arms'].items()}) for r in pairs]
    robust = prior.report(stable,ARMS)
    for k in ARMS:
        base[k].update(stable=robust[k]['legal'],stable_against=robust[k]['against'])
        both = [np.subtract(a['measured']['exit'],a[k]['exit']) for r in pairs
                if (a:=r['arms'])[k]['exit'] is not None and a['measured']['exit'] is not None]
        base[k]['exit_pairs'] = len(both)
        base[k]['exit_change'] = np.median(both,axis=0).tolist() if both else None
    return base


def decision(stats,rows):
    a = stats['medium']['all']['measured']
    b = stats['medium']['openings']
    before = stats['medium']['all']['alternative']
    halves = {r['game']//12 for r in rows if not r['leg'] and all(r['medium']['arms']['measured']['wins'])
              and not all(r['medium']['arms']['alternative']['wins'])}
    return dict(gain=all(a[j][k]['trimmed']>0 for j in ('against','stable_against') for k in ARMS[:2]),
                openings=b['measured']['legal']>=b['expanded']['legal'] and halves=={0,1},
                motion=all(a[k][m]<=1.1*before[k][m] for k in ('issued','measured')
                           for m in ('turns','jerk_speed')))


def main():
    files = [ROOT/'branches.json',ROOT/'practice.json',Path(__file__),Path(prior.__file__),Path(trials.__file__)]
    data,log = [json.loads(p.read_text()) for p in files[:2]]
    assert all(prior.digest(p)==h for d in (data,log) for p,h in d['pins'].items())
    rows = data['rows']
    assert len(rows)==93 and sum(r['leg']==0 for r in rows)==24
    stats = {m:dict(all=condition(rows,m),openings=condition([r for r in rows if r['leg']==0],m))
             for m in ('stock','medium')}
    doc = dict(stats=stats,checks=decision(stats,rows),pins=old.pins(files),
               cpu=data['cpu']+log['cpu']+process_time())
    with (ROOT/'results.json').open('x') as f:
        json.dump(doc,f,allow_nan=False,indent=2)
        f.write('\n')
    for m,group in stats.items():
        for label,s in group.items():
            for k,a in s.items():
                print(m,label,k,a['legal'],a['stable'],a['contacts'],a['exit_change'],a['measured']['turns'])
    print(doc['cpu'],doc['checks'])


if __name__=='__main__':
    main()
