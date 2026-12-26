"""CL1231. Independent verification of three fourth-approach readouts."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import after_motion as run,movement_field_score as old
from .after_motion import BANK,ROOT,ROLES
from .movement_field_score import source,original,linear,paired,panel,sim,base,study,matched_compare


@lru_cache
def examples():
    z,y,w = zip(*json.loads(BANK.read_text()))
    return np.array(z),np.array(y),np.array(w)


def increment(x,mode):
    if mode=='coast':
        return np.zeros(3)
    if mode=='repeat':
        return old.increment([3.,*x[1:]],True)
    assert mode=='follow'
    z,y,w = examples()
    d = np.square(z-x).sum(axis=1)
    return np.average(y,axis=0,weights=w*np.exp((d.min()-d)/(2*.70**2)))


def check(rows):
    old.check_scope(rows)
    prior = None
    for r in rows:
        old_u = origin = np.asarray(r['prefix']['origin'][1:4])/linear.STEP
        delta = np.zeros(3)
        for t in r['trace']:
            x = run.point(t,old_u,origin,delta,prior)
            now = np.asarray(t['issued'][1:4])/linear.STEP
            assert (t['after'] is None)==(x is None)
            if x is not None:
                assert t['field'] is None
                y = increment(x,r['role'])
                np.testing.assert_allclose(t['after']['x'],x,rtol=0,atol=1.e-10)
                np.testing.assert_allclose(t['after']['change'],y,rtol=0,atol=1.e-9)
                low = np.maximum(np.maximum(-34,origin-34),old_u-8)
                high = np.minimum(np.minimum(34,origin+34),old_u+8)
                np.testing.assert_array_equal(now,np.clip(np.floor(old_u+y+.5),low,high))
            delta,old_u = now-old_u,now
        prior = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),prior)


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='recent']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        check(rows)
        changed = False
        for a,b in zip(rows,ref,strict=True):
            assert all(a[f]==b[f] for f in ('seed','level','warm','framing','angle','release_z'))
            if changed:
                continue
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert t['after'] is not None
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


def motion(r):
    h = r['contacts']
    if len(h)<3 or not all(c['speed']>.05 and c['rise']>=.045 for c in h[1:3]):
        return
    u = np.asarray([t['issued'][1:4] for t in r['trace']])/linear.STEP
    origin = np.array(r['prefix']['origin'][1:4])/linear.STEP
    lo = np.maximum(-34,origin-34)
    i = max(i for i,t in enumerate(r['trace']) if t['i']/30<=h[2]['time'])
    touch = len(h)>3
    j = max(j for j,t in enumerate(r['trace']) if t['i']/30<=(h[3]['time'] if touch else h[2]['time']+.25))
    q = np.array(r['trace'][i]['encoder'])/linear.STEP
    return dict(seed=r['seed'],level=r['level'],origin=float(origin.mean()),remainder=float((u[i]-lo).mean()),
                pitch=float((q-origin).sum()*linear.STEP),side=h[2]['outgoing'][1]*1000,
                radius=h[2]['radius']*1000,touched=touch,travel=float(np.abs(np.diff(u[i:j+1],axis=0)).sum()/3),
                v=h[3]['speed']*1000 if touch else None,active=touch and h[3]['speed']>.05 and h[3]['rise']>=.045)


def report(trial,roles,verify,files,refs,readout):
    start = process_time()
    root = trial.ROOT
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),roles)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(trial.path(g))}
    for k,archive in refs.items():
        src = archive.ROOT/'results.json'
        data = json.loads(src.read_text())
        files.update({src,*map(Path,data['pins'])})
        groups[k],waits[k] = data['groups'][k],data['waits'][k]
        holds.extend(r for r in data['holds'] if r['role']==k)
        traces.update({(k,r['seed']):r for g in range(4) for r in sim.play.read(archive.path(g)) if r['role']==k})
    with patch.object(study.panel.run,'LEVEL',(.66,.76)):
        scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        rows = [traces[k,r['seed']] for r in groups[k]]
        s['contacts'] = source.contacts(rows)
        s['phases'] = source.phases(groups[k])
        s['reads'] = sum(bool(t.get(readout)) for r in rows for t in r['trace'])
        s['fourth'] = [x for r in rows if (x:=motion(r))]
        assert [x['active'] for x in s['contacts'].values()]==[s['all'][j] for j in ('second','pair','triple')]
        assert len(s['fourth'])==s['all']['pair']
        print(k,s['all'])
    contrasts = {}
    for a in roles:
        v = matched_compare(a,groups,waits,traces,scores)
        for k,c in v.items():
            c['checks']['longer'] = scores[a]['all']['triple']>scores[k]['all']['triple']
            c['common'] = {j:source.common(scores[a]['contacts'][j]['detail'],scores[k]['contacts'][j]['detail'])
                           for j in (2,3,4)}
        contrasts[a] = v
    d.update(statistics=scores,contrasts=contrasts,
             passed={a:{k:all(c['checks'].values()) for k,c in v.items()} for a,v in contrasts.items()})
    base.save(root,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',BANK,*[run.path(g) for g in range(4)]}
    report(run,ROLES,verify,files,dict(recent=run.prior,carry=run.prior.prior),'after')
