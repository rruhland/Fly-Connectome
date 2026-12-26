"""CL1609. Learn paired advantages before the cue and evaluate on later starts."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import split_pace as model,rim_target_score as prior
from .rim_target_score import archive,grades
from .split_pace import ROOT,ROLES


def choices(train,test):
    # Transform the metric for the shared CL1605 comparison. All actions
    # are available on the first packet even when the later cue is narrow.
    def key(r):
        return np.array(r['x'])/model.pace.vision.SCALE*model.pace.memory.SCALE
    a = [dict(wide=True,f=key(r),wins=r['wins']) for r in train]
    b = [dict(wide=True,f=key(r)) for r in test]
    return prior.choose(a,b,count=len(ROLES)-1)


def compact(r,wide):
    n = min(r['steps'])
    u = np.array(r['rates'])[:,:n-1]
    q = np.array(r['q'])[:,:n]
    assert np.all(abs(u)<=.8) and np.all(u[:,46+r['lead']:]==0.)
    first = []
    for i in range(len(u)):
        delta = np.flatnonzero((u[i]!=u[0]).any(axis=1))
        k = int(delta[0]) if len(delta) else None
        first.append(k)
        np.testing.assert_array_equal(q[i,:k+1 if k is not None else n],q[0,:k+1 if k is not None else n])
    d = np.diff(q,axis=1)
    command = abs(np.diff(u,axis=1)).sum((1,2))
    joint = abs(np.diff(d,axis=1)).sum((1,2))*60.
    turns = ((d[:,1:]*d[:,:-1]<0)&(abs(d[:,1:])>.001)&(abs(d[:,:-1])>.001)).sum((1,2))
    gap = np.linalg.norm(q-q[:1],axis=2)
    keep = ('id','panel','game','leg','x','lead','wins','hit','ms')
    return dict({k:r[k] for k in keep},wide=wide,ordinary=r['revision']['length']>4,first=first,
        command=command.tolist(),joint=joint.tolist(),turns=turns.tolist(),
        cue=gap[:,r['lead']].tolist(),peak=gap.max(1).tolist())


def summarize(rows):
    w = np.array([r['wins'] for r in rows])
    h = np.array([r['hit'] for r in rows])
    roles = dict(zip(ROLES,grades(w,h),strict=True))
    for i,k in enumerate(ROLES):
        for name in ('command','joint','turns','cue','peak'):
            roles[k][name] = float(np.mean([r[name][i] for r in rows]))
        roles[k]['early'] = sum(r['first'][i] is not None and r['first'][i]<r['lead'] for r in rows)
    old = w[:,0,0]
    usable = w[:,:,:-1]
    return dict(n=len(rows),roles=roles,
        saved=int(sum(~old&usable[:,0].any(1))),stable=int(sum(~old&usable.all(1).any(1))),
        miss_saved=int(sum(~h[:,0]&usable[:,0].any(1))),
        strict=int(sum(~w[:,:,0].any(1)&usable.all(1).any(1))),
        lead=np.percentile([r['lead'] for r in rows],[0,50,100]).tolist(),
        ms=np.percentile([r['ms'] for r in rows],[50,99,100],axis=0).tolist(),
        late=(np.asarray([r['ms'] for r in rows])>1000/60).sum(0).tolist())


def uptake(train,test):
    selected = choices(train,test)
    result = {}
    for k,indices in selected.items():
        w = np.array([np.asarray(r['wins'])[:,[0,i]] for r,i in zip(test,indices,strict=True)])
        h = np.array([[r['hit'][0],r['hit'][i]] for r,i in zip(test,indices,strict=True)])
        result[k] = dict(indices=indices,counts=np.bincount(indices,minlength=len(ROLES)).tolist(),
                         **grades(w,h)[1])
    return result


def run():
    start = process_time()
    trial = ROOT/'trials.json.gz'
    reference = prior.ROOT/'results.json'
    files = [trial,reference,Path(__file__),Path(prior.__file__),Path(model.__file__)]
    data = archive.read(trial)
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    assert tuple(data['roles'])==ROLES
    old = {(r['id'],r['leg']):r for r in archive.read(reference)['rows'] if r['panel']!=909}
    rows = []
    for r in data['rows']:
        ordinary = r['revision']['length']>4
        ref = old.pop((r['id'],r['leg']),None)
        assert ordinary==(ref is not None)
        if ordinary:
            assert ref['wins'][0][0]==r['wins'][0][0] and ref['hit'][0]==r['hit'][0]
        rows.append(compact(r,ref['wide'] if ordinary else None))
    assert not old
    train,test = rows[:113],rows[113:]
    assert len(test)==115 and all(r['panel']==914 for r in train) and all(r['panel']==1102 for r in test)
    assert {r['id'] for r in train}.isdisjoint(r['id'] for r in test)
    stats = {}
    for name,group in (('914',train),('1102',test),('all',rows)):
        stats[name] = summarize(group)
        stats[name+'_ordinary'] = summarize([r for r in group if r['ordinary']])
        stats[name+'_wide'] = summarize([r for r in group if r['wide']])
    use = stats['914']['saved']>=2 and stats['914']['stable']>=1
    transfer = uptake(train,test) if use else None
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    report = dict(rows=rows,stats=stats,transfer=transfer,pins=pins,cpu=process_time()-start)
    with (ROOT/'results.json').open('x') as handle:
        json.dump(report,handle,separators=(',',':'),allow_nan=False)
    print(stats['all'],transfer is not None,report['cpu'])


if __name__=='__main__':
    run()
