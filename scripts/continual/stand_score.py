"""CL026. Stand diagnosis and matched practice curves."""
import json

import numpy as np
from .stand import ROOT, DATA, BRANCHES, DELTA, braking, read, digest
from .braking_score import practice


def masks(d,idx):
    a,m,y,s = (d[k][:,idx] for k in ('approach','motion','win','stress'))
    hit = a[...,18]>0
    assert not (y&~hit).any() and not (s&~y[:,:,None]).any()
    normal = a[...,7:10]*np.sign(a[...,8:9])
    off = m[...,:3]-a[...,4:7]
    face = hit & (np.linalg.norm(np.cross(off,normal),axis=2)<=.076) & ((normal*off).sum(2)>0)
    stable = y & s.all(2)
    return dict(hit=hit,face=face,legal=y,face_win=y&face,paired=stable,paired_face=stable&face)


def evaluate():
    meta = read(ROOT/'cases.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    assert meta['branches']==list(BRANCHES) and meta['delta']==DELTA.tolist()
    assert np.isclose(meta['timestep'],1/480)
    with np.load(braking.DATA) as old,np.load(DATA) as data:
        d = dict(data)
        np.testing.assert_allclose(d['goals'][:,0],np.c_[old['pose'],old['eta']])
        assert d['win'].shape==(34,192)
        sets = dict(clamp=masks(old,slice(0,64)))
    for j,name in enumerate(BRANCHES):
        sets[name] = masks(d,slice(64*j,64*j+64))
    results = {}
    for name,current in sets.items():
        info = dict(practice=practice(current['legal'],current['paired']))
        for label,subset in [('early',slice(0,14)),('later',slice(14,34))]:
            info[label] = {k:dict(available=int(y[subset].any(1).sum()),
                              first=int(y[subset,0].sum()),total=int(y[subset].sum()),
                              cases=np.arange(34)[subset][y[subset].any(1)].tolist())
                           for k,y in current.items()}
        for reference in ('clamp','original'):
            base = sets[reference]['paired'].any(1)
            now = current['paired'].any(1)
            info['vs_'+reference] = dict(added=np.flatnonzero(~base&now).tolist(),
                                         lost=np.flatnonzero(base&~now).tolist())
        results[name] = info
    threshold = max(6,results['original']['later']['paired']['available']+2)
    passed = [name for name in ('translated','teacher') if
              results[name]['later']['paired']['available']>=threshold and
              results[name]['early']['paired']['available']>=2]
    return dict(results=results,advance=passed,
                trials=int(d['win'].size+2*d['win'].sum()),cpu=meta['cpu'])


if __name__=='__main__':
    out = evaluate()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['advance'],out['trials'],out['cpu'])
    for name,row in out['results'].items():
        print(name,row['vs_clamp'])
        for panel in ('early','later'):
            print(panel,{k:(v['available'],v['first'],v['total']) for k,v in row[panel].items()})
        print('six',[v['curve']['6'] for k,v in row['practice'].items() if isinstance(v,dict) and 'curve' in v],
              row['practice']['shuffle']['6'],row['practice']['advance'])
