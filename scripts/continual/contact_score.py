"""Signed timing substitution diagnostics and public switch audit for CL029."""
import json
import numpy as np
from .contact_phase import ROOT, DATA, base, read, digest

MOUNTS = ('clamp','stand')
METHODS = ('unchanged','half','full')


def features(d):
    a,m = d['approach'],d['motion']
    hit = a[...,18]>0
    normal = a[...,7:10]*np.sign(a[...,8:9])
    offset = m[...,:3]-a[...,4:7]
    distance = np.linalg.norm(np.cross(offset,normal),axis=-1)
    face = hit&(distance<=.076)&((normal*offset).sum(-1)>0)
    return dict(hit=hit,face=face,phase=a[...,0]*60-d['times'],
                radius=distance*1000,angle=np.rad2deg(np.arcsin(np.clip(normal[...,2],-1,1))),
                forward=m[...,7],height=m[...,2],time=a[...,0]*60)


def med(y):
    assert np.isfinite(y).all()
    return float(np.median(y)) if y.size else None


def contacts(f,y,idx,b,j):
    hit = f['hit'][idx,b,j]
    mutual = hit&f['hit'][idx,1-b,0]
    diff = f['phase'][idx,b,j]-f['phase'][idx,1-b,0]
    detail = {key:med(v[idx,b,j][hit]) for key,v in f.items() if key not in ('hit','face')}
    return dict(n=len(idx),hits=int(hit.sum()),faces=int(f['face'][idx,b,j].sum()),
                wins=int(y[idx,b,j].sum()),common=int(mutual.sum()),median=detail,
                phase_gap=med(abs(diff[mutual])))


def score(y,indices,b,mask,j):
    same = y[:,b,0]
    now = np.where(mask,y[:,b,j],same)
    if j==-1:
        now = y[:,b].any(1)
    gained = indices[(now&~same)[indices]]
    lost = indices[(~now&same)[indices]]
    return dict(wins=int(now[indices].sum()),net=len(gained)-len(lost),
                gained=gained.tolist(),lost=lost.tolist())


def passes(name,key,results):
    a,b = [results[k][name][key] for k in ('rapid','other')]
    first,second = {'clamp':(10,5),'stand':(-2,10)}[name]
    return (a['paired']['net']>=first and b['paired']['net']>=second
            and min(a['legal']['net'],b['legal']['net'])>=0)


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(f)==h for f,h in meta['pins'].items())
    low = np.array([r['low'] for r in read(base.ROOT/'cases.json')['rows']])
    with np.load(DATA) as receipt,np.load(base.DATA) as prior:
        d = dict(receipt)
        y,pair = d['win'],d['stress'].all(-1)
        np.testing.assert_array_equal(y[:,:,0],prior['win'][:,:,-1])
        np.testing.assert_array_equal(d['stress'][:,:,0],prior['stress'][:,:,-1])
    f = features(d)
    assert y.shape==(203,2,3) and not (y&~f['hit']).any() and not (pair&~y).any()
    results,details = {},{}
    for label,idx in (('rapid',np.arange(61)),('other',np.arange(61,203))):
        results[label],details[label] = {},{}
        for b,name in enumerate(MOUNTS):
            mask = low if b==0 else ~low
            results[label][name] = {method:dict(legal=score(y,idx,b,mask,j),paired=score(pair,idx,b,mask,j))
                  for j,method in [*enumerate(METHODS),(-1,'any')]}
            details[label][name] = {group:{method:contacts(f,y,idx[selected[idx]],b,j)
                    for j,method in enumerate(METHODS)} for group,selected in [('low',low),('upper',~low)]}
    advance = {name:[m for m in METHODS[1:] if passes(name,m,results)] for name in MOUNTS}
    memory = [name for name in MOUNTS if all(r[name]['any']['paired']['net']>=10 for r in results.values())]
    return dict(scores=results,contacts=details,advance=advance,memory=memory,
                cpu=meta['cpu'],trials=int(y.size+2*y.sum()))


if __name__=='__main__':
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['advance'],out['memory'],out['cpu'],out['trials'])
    for label,panel in out['scores'].items():
        for name,v in panel.items():
            print(label,name,[(method,r['legal']['wins'],r['paired']['wins']) for method,r in v.items()])
            for group,tests in out['contacts'][label][name].items():
                print(group,[(key,r['hits'],r['faces'],r['wins'],round(r['phase_gap'],2)) for key,r in tests.items()])
