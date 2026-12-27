"""CL1717. Aggregate within movements before averaging across sources."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import nonlinear_recall_trials as study
from .nonlinear_recall_trials import ROOT,read,digest,NAMES

OUT = ROOT/'results.json'


def errors(r,name):
    if name=='linear':
        return np.array(r['scores']['route']['linear'])
    return np.array(r['scores'][name]['err'])


def methods(rows):
    return (*NAMES,'linear',*(['masked'] if all('masked' in r['scores'] for r in rows) else []))


def summary(rows):
    report = {}
    for name in methods(rows):
        x = np.array([[np.mean(errors(r,name)[:k]) for k in (1,5,None)] for r in rows])
        report[name] = dict(mae=x.mean(0).tolist())
    reference = np.array([np.mean(errors(r,'route')) for r in rows])
    for name in report:
        d = np.array([np.mean(errors(r,name)) for r in rows])-reference
        report[name].update(gains=int(sum(d>1e-9)),harms=int(sum(d< -1e-9)))
    return dict(n=len(rows),roles=report)


def timings(rows):
    timings = {}
    for name in NAMES:
        info = [r['scores'][name] for r in rows]
        def percent(v):
            return np.percentile(v,[50,99,100]).tolist()
        first = [s['setup']+s['ms'][0] for s in info]
        all_ms = [t for s in info for t in s['ms']]
        timings[name] = dict(steps=len(all_ms),start=percent(first),ms=percent(all_ms),
                             tail=percent([s['tail'] for s in info]),
                             seconds=sum(s['total'] for s in info)/1000)
    return timings


def analyze(rows):
    data = {k:[r for r in rows if r['kind']==k] for k in ('desk','table','bounce')}
    desk = data['desk']
    data['first'] = desk[:1]
    data['later'] = desk[10:]
    data['later_except_56'] = [r for r in desk[10:] if str(r['key'])!='56']
    data['56'] = [r for r in desk if str(r['key'])=='56']
    data['returns'] = [r for r in desk if not r['index'] and r['group']]
    assert list(map(lambda r:str(r['key']),data['returns']))==['46','51','55']
    for j in range(4):
        data['omit'+str(j)] = [r for r in desk if r['group']!=j]
    stats = {name:summary(v) for name,v in data.items()}
    def improves(r,k):
        return np.mean(errors(r,k))>np.mean(errors(r,'route'))+1e-9
    retrieval = all(improves(r,'masked') for r in data['returns'])
    transfer = all(improves(r,k) for k in ('own','own_route') for r in desk if not r['index'])
    transfer &= all(stats['omit'+str(g)]['roles'][k]['mae'][2]>
                    stats['omit'+str(g)]['roles']['route']['mae'][2]+1e-9
                    for g in range(4) for k in ('own','own_route'))
    individual = [dict(key=r['key'],index=r['index'],group=r['group'],selected=r['scores']['route']['selected'],
                       roles=summary([r])['roles']) for r in desk]
    return dict(stats=stats,individual=individual,retrieval=retrieval,transfer=transfer,
                timing=timings(rows),desk_timing=timings(desk))


def main():
    data = read(study.OUT)
    assert all(digest(k)==v for k,v in data['pins'].items())
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in (study.OUT,Path(__file__))}
    report = analyze(data['rows'])
    with OUT.open('x') as f:
        json.dump(dict(pins=pins,cpu=process_time(),**report),f,separators=(',',':'),allow_nan=False)
    print(report['retrieval'],report['transfer'],process_time())


if __name__=='__main__':
    main()
