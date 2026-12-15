"""CL031. Coverage comparison including the original controllers."""
import json

import numpy as np
from .archive_motor import ROOT,DATA,base,digest,read


def compare(old,new,low,idx):
    mixed = np.where(low,old,new)
    def row(current):
        return dict(n=int(current[idx].sum()),added=idx[(current&~old)[idx]].tolist(),
                    lost=idx[(~current&old)[idx]].tolist())
    return dict(motor=row(old),recorded=row(new),mixed=row(mixed),either=row(old|new))


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(f)==h for f,h in meta['pins'].items())
    rows = read(base.ROOT/'cases.json')['rows']
    low = np.array([r['low'] for r in rows])
    rapid = np.arange(203)<61
    with np.load(base.DATA) as ref,np.load(DATA) as d:
        y,paired = d['win'],d['stress'].all(-1)
        old,st = ref['win'][:,:,-1],ref['stress'][:,:,-1].all(-1)
        hit = d['approach'][...,18]>0
        assert not (paired&~y).any() and not (y&~hit).any()
        contact = d['approach'][...,0]*60
        later = hit&(contact>d['ticks'][:,None]+1e-8)
        padded = hit&(contact>d['remaining'][:,None]+1e-8)
    masks = dict(rapid=rapid,other=~rapid,rapid_low=rapid&low,rapid_upper=rapid&~low,
                 other_low=~rapid&low,other_upper=~rapid&~low)
    results = {}
    for label,subset in masks.items():
        idx = np.flatnonzero(subset)
        results[label] = {}
        for b,name in enumerate(('clamp','stand')):
            results[label][name] = dict(n=len(idx),contacts=int(hit[idx,b].sum()),
                past_window=idx[later[idx,b]].tolist(),padded=idx[padded[idx,b]].tolist(),
                wins_past=int((later[idx,b]&y[idx,b]).sum()),
                legal=compare(old[:,b],y[:,b],low,idx),paired=compare(st[:,b],paired[:,b],low,idx))
    def gain(label,key):
        v = results[label]['stand'][key]
        return v['mixed']['n']-v['motor']['n']
    keep = all(gain(k,'paired')>=n and gain(k,'legal')>=0 for k,n in [('rapid',3),('other',5)])
    return dict(results=results,advance=keep,cpu=meta['cpu'],trials=int(y.size+2*y.sum()))


if __name__=='__main__':
    out = report()
    print(out['advance'],out['cpu'],out['trials'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for k,g in out['results'].items():
        for name,r in g.items():
            print(k,name,r['n'],r['contacts'],len(r['past_window']),r['wins_past'],len(r['padded']),
                  [(v['n'],r['paired'][key]['n']) for key,v in r['legal'].items()])
