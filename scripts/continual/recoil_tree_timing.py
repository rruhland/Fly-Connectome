"""CL1807. Test before the later write and with quantized public Desk receipts."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import recoil_tree_score as score
from .recoil_tree_score import ROOT,old,past,util,model


def split():
    data = old.past.data
    d = data.read(data.TRIALS)
    step,lo,hi = np.array(d['limits'])[:,1:4]
    out = {}
    for r,v in zip(d['rows'],data.read(data.OLD)['rows'],strict=True):
        pos = [np.asarray(v['ref'][1:4])]
        for u in r['rates'][data.BOTH]:
            pos.append(np.clip(pos[-1]+np.asarray(u[1:4])*step,lo,hi))
        out[(r['id'],r['leg'])] = np.rad2deg(np.array(pos))
    return out


def known(u):
    """Through first write at read 0, then through first write at every later read."""
    return np.diff(np.concatenate([u[:1],u[1::2]]),axis=0)


def adjust(data,paths,earlier,counts):
    for g,k,j,i,u,q in data:
        if k=='desk' and counts:
            q = np.rint(q/old.STEP)*old.STEP
            goals = np.rint(u.cumsum(axis=0)/old.STEP)*old.STEP
            u = np.diff(goals,axis=0,prepend=np.zeros((1,3)))
        if k=='table' and earlier:
            pos = paths[i][:len(u)*2+1]
            np.testing.assert_allclose(np.diff(pos[::2],axis=0),u,atol=1.e-9,rtol=0)
            u = known(pos)
        yield g,k,j,i,u,q


def change(rows,source):
    x = np.array([((r['p']['delete_'+source]-r['event'])**2-(r['p']['shared']-r['event'])**2)
                   for r in rows])
    ids = [str(r['key']) for r in rows]
    omit = {k:float(x[np.array(ids)!=k].mean()) for k in sorted(set(ids))}
    return dict(gain=float(x.mean()),worst=min(omit.values()),by_omission=omit)


def sensitivity(data,before):
    src = json.loads(gzip.decompress(past.BASE.read_bytes()))
    base = {(r['id'],r['t'],r['axis']):r for r in src['rows'] if r['eligible']}
    ref = past.replay(data[:270],base)
    rows = score.replay(data,iter(ref))
    changed = {k:0 for k in (*score.DOMAINS,'extra')}
    for a,b in zip(before,rows,strict=True):
        assert all(a[k]==b[k] for k in ('g','kind','j','t','axis','event'))
        if tuple(a['features'])!=b['features']:
            changed[a['kind']] += 1
    return dict(stats=score.summarize(rows),changed=changed,checks=omissions(rows))


def omissions(rows):
    return {kind:{source:change([r for r in rows if r['kind']==kind and r['g']>=2],source)
                  for source in score.DOMAINS if source!=kind} for kind in (*score.DOMAINS,'extra')}


def main():
    start = process_time()
    files = [ROOT/'results.json.gz',ROOT/'TIMING.md',Path(__file__),
             *(Path(m.__file__) for m in (score,old,past,model,old.source,old.past.data))]
    before = json.loads(gzip.decompress(files[0].read_bytes()))['rows']
    data = list(old.streams(files,old.logs.recorded()))+list(score.extra(files))
    paths = split()
    comparisons = {}
    for role,earlier,counts in [('counts',False,True),('first',True,False),('both',True,True)]:
        out = sensitivity(list(adjust(data,paths,earlier,counts)),before)
        comparisons[role] = out
        print(role,out['changed'],flush=True)
        for k,v in out['stats'].items():
            print(k,*(round(v['late'][r]['brier'],6) for r in ('shared','own','no_body','reset')),
                  v['late']['shared']['tp'],v['late']['shared']['fp'],v['transfer'],flush=True)
    d = dict(pins=util.pins(files),comparisons=comparisons,initial=omissions(before),cpu=process_time()-start)
    with (ROOT/'timing.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(d,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
