"""CL1711. Separate switch costs, within-task protection and the benefit of reuse."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import predictive_switch_trials as trial
from .predictive_switch_trials import ROOT,TRIAL,NAMES,data

OUT = ROOT/'results.json'
WINDOWS = dict(all=slice(None),first=slice(1),next=slice(1,5),rest=slice(5,None))


def estimates(rows,name,span=slice(None)):
    return np.array([np.mean(r['errors'][name][span]) for r in rows])


def summary(rows):
    modes = (*NAMES,'masked') if all('masked' in r['errors'] for r in rows) else NAMES
    values = {}
    ref = estimates(rows,'router')
    for k in modes:
        d = estimates(rows,k)-ref
        info = dict(gain=int(sum(d>1.e-9)),harm=int(sum(d< -1.e-9)))
        for name,window in WINDOWS.items():
            info[name] = float(estimates(rows,k,window).mean())
        values[k] = info
    return dict(n=len(rows),stats=values)


def analyze(rows):
    assert len(rows)==252
    report,omissions = {},{}
    tasks = ('bounce','table')
    switches = [r for r in rows if 'masked' in r['errors']]
    assert len(switches)==7
    report['switches'] = summary(switches)
    report['returns'] = summary(switches[1:])
    for t in tasks:
        sample = [r for r in rows if r['task']==t]
        report[t] = summary(sample)
        report[t+'_returns'] = summary([r for r in switches[1:] if r['task']==t])
        report[t+'_later'] = summary([r for r in sample if r['within']>0])
        values = estimates(sample,'pooled')-estimates(sample,'router')
        g = np.array([r['group'] for r in sample])
        omissions[t] = [float(values[g!=k].mean()) for k in range(4)]
    blocks = []
    for i in range(4):
        for t in tasks:
            sample = [r for r in rows if r['group']==i and r['task']==t]
            seq = [r['logs']['router']['selected'] for r in sample]
            first = sample[0]['logs']['router']
            j = first['keys'].index(first['selected'])
            posterior = [p[j] for p in first['prob']]
            blocks.append(dict(group=i,task=t,counts={str(k):seq.count(k) for k in set(seq)},
                               summary=summary(sample),first=summary(sample[:1]),posterior=posterior))
    criteria = dict(protect=all(min(omissions[t])>0 and
                         report[t]['stats']['pooled']['all']>report[t]['stats']['router']['all']
                         for t in tasks),
                    retrieve=report['table_returns']['stats']['masked']['all']>
                             report['table_returns']['stats']['router']['all'],
                    transfer=all(report[t]['stats']['separate_router']['all']>
                                 report[t]['stats']['router']['all'] for t in tasks))
    return dict(stats=report,blocks=blocks,omit=omissions,criteria=criteria)


def main():
    inputs = data.read(TRIAL)
    assert all(data.digest(k)==v for k,v in inputs['pins'].items())
    pins = {str(p.resolve().relative_to(Path.cwd())):data.digest(p)
            for p in (Path(__file__),TRIAL,Path(trial.__file__))}
    result = analyze(inputs['rows'])
    with OUT.open('x') as f:
        json.dump(dict(pins=pins,**result,cpu=process_time()),f,separators=(',',':'),allow_nan=False)
    print(result['criteria'],result['omit'],process_time())


if __name__=='__main__':
    main()
