"""CL1784. Reconstruct every controller decision and grade independent images."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import travel_play as study
from .travel_play import trial,old,fit,ROOT,MODES
from .drive_choice_score import src,check,common,run,archive
from . import paired_departure_score as pair, bounce_value as eye


def check_motor(i,mode,r,p,state,w,play,sim):
    e = pair.example(i,r,p,mode)
    x = fit.fit.baseline(e)
    if mode=='prior':
        features = x[None]
    else:
        features = fit.apply(x,fit.design(e['frames']),w)
    u,q = play(p,e,features,state[None].copy(),learning='fixed' if mode=='frozen' else 'carry',
               detail=True)
    common.validate(e,u)
    np.testing.assert_array_equal(u[0],e['tape'],err_msg=str((i,mode)))
    np.testing.assert_allclose(q[0,:,:3],[t['measured'][1:4] for t in r['trace'][16:]],
                               atol=1.e-8,rtol=0)
    for j,t in enumerate(e['frames']):
        k = e['r']['start']+j
        v = u[0,k-1,1:4]-u[0,k-2,1:4]
        body = q[0,k,3:6]
        np.testing.assert_allclose(body,t['rateReadout']['body'],atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(q[0,k,6:9],t['encoder'])
        d = features[0,j]-x[j]
        rate = d[2::11]+d[3::11]*np.clip((body-.45)/.32,-1.5,1.5)+d[5::11]*v/8
        np.testing.assert_allclose(rate,t.get('driveChange',[0.]*3),atol=1.e-9,rtol=0)
    n,h = common.grade(sim,e,u)
    actual = sim(p,u,e['setup'])[0]
    np.testing.assert_allclose(actual[actual[:,3]>0,:5],np.array(e['r']['expected']).reshape(-1,5),
                               rtol=0,atol=1.e-7)
    assert check.count(r,45)==n[6,0] and check.count(r,50)==h[6,0]
    low,power = fit.study.height(actual[None],e['deadline'])
    assert power[0]==n[6,0]
    arcs = eye.read(r['detections'])
    return dict(phases=n[:,0],high_phases=h[:,0],floor=int(n.min()),strong=int(h.min()),
                decisions=len(e['frames']),film=e['r'],arcs=arcs,
                heights=int((low[0]>=45).sum()),rise=actual[:4,1]*1000)


def one(i,files,constants,w,play,sim):
    g = i//4%4
    batch,ends,proof = {},{},{}
    for mode in MODES if i<24 else ('select',):
        with study.config(mode):
            r,proof[mode],ends[mode],state = old.verify(i,mode,files)
        batch[mode] = [r]
    if i>=24:
        assert r['level'] is None and not any(t['started'] for t in r['trace'])
        return dict(seed=r['seed'],level=None,proof=proof)
    ref = batch['prior'][0]
    with study.config('prior'):
        p = old.mechanics(i,ref,constants)
        with trial.config(i):
            item, = check.compare(g,batch,ends)
    for k in MODES:
        r, = batch[k]
        assert all(ref[a]==r[a] for a in ('warm','idle','prefix','local_body'))
        with study.config(k):
            item[k].update(check_motor(i,k,r,p,state,w,play,sim))
    item['proof'] = proof
    return item


def block(a,b):
    files = [*study.inputs(),Path(__file__),Path(pair.__file__),Path(eye.__file__),Path(fit.study.__file__),
             Path(eye.eye.__file__),Path(eye.__file__).with_name('arc_crossing.py')]
    constants = archive.sim.constants()
    w = np.array(pair.read(study.FIT)['w'][14])[None]
    rows = []
    with pair.runtime() as (play,sim):
        for i in range(a,b):
            rows.append(one(i,files,constants,w,play,sim))
            print(i,pair.cpu(),flush=True)
    cpu = pair.cpu()+sum(v['cpu'] for r in rows for v in r['proof'].values())
    payload = dict(rows=rows,cpu=cpu,pins=src.pins(files))
    with (ROOT/f'check-{a}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(payload,allow_nan=False,default=lambda v:v.tolist()).encode(),mtime=0))


if __name__=='__main__':
    block(*map(int,sys.argv[1:]))
