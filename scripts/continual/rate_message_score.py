"""CL1814. Reconstruct the decision, fresh observations and graded behavior."""
import json
from pathlib import Path
import sys

import numpy as np

from . import rate_message_play as study
from .rate_message_play import (ROOT,base,player,motor,trained,trial,old,pair,src)

ROLES = ('prior','active',*study.ROLES)


def verify_motor(i,r,state,shift,p,play,sim):
    s = base.study.slot(i)
    with base.config(i,'prior',base.folder(i)):
        e = pair.example(s,r,p)
    x = pair.fit.baseline(e)
    law = np.asarray(json.loads(player.FIT.read_bytes())['w'])[None]
    y = player.fit.apply(e,x,player.fit.basis(e),player.fit.projection(e['frames']),law)[0]
    b = motor.basis(e['frames'])
    z = motor.apply(y,b,shift)
    u,q = play(p,e,z,state[None].copy(),detail=True)
    base.checkup.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e['tape'])
    np.testing.assert_allclose(q[0,:,:3],[t['measured'][1:4] for t in r['trace'][16:]],atol=1.e-8,rtol=0)
    rate = np.clip(b@shift,-7.,7.)
    for j,t in enumerate(e['frames']):
        k = e['r']['start']+j
        v = u[0,k-1,1:4]-u[0,k-2,1:4]
        body = q[0,k,3:6]
        np.testing.assert_allclose(body,t['rateReadout']['body'],atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(q[0,k,6:9],t['encoder'])
        np.testing.assert_allclose(rate[j],t['rateChange'],atol=1.e-9,rtol=0)
        d = z[0,j]-x[j]
        full = d[2::11]+d[3::11]*np.clip((body-.45)/.32,-1.5,1.5)+d[5::11]*v/8
        np.testing.assert_allclose(full,t['driveChange'],atol=1.e-9,rtol=0)
    n,h = base.checkup.common.grade(sim,e,u)
    actual = sim(p,u,e['setup'])[0]
    np.testing.assert_allclose(actual[actual[:,3]>0,:5],np.array(e['r']['expected']).reshape(-1,5),
                               rtol=0,atol=1.e-7)
    assert base.check.count(r,45)==n[6,0] and base.check.count(r,50)==h[6,0]
    return dict(phases=n[:,0],high_phases=h[:,0],floor=int(n.min()),strong=int(h.min()))


def record(i,h,policy,weights,mean,ref,constants,files,play,sim):
    fresh = dict(i=i,seed=ref['seed'],proof={})
    original, = pair.read(study.path(i,'base'))
    row = study.design(i,h,original,weights,mean)
    assert policy==dict(i=i,rows=row)
    live = dict(base=original)
    states,ends = {},{}
    for role,q in row.items():
        if q['use']!=role:
            continue
        with study.config(i,role,np.asarray(q['shift'])) as mode:
            r,proof,end,state = old.verify(base.study.slot(i),mode,files)
        assert all(r[k]==original[k] for k in ('warm','idle','prefix','release_z','local_body','seed'))
        assert not proof['removed']
        if i>=48:
            assert r['level'] is None and not any(t['started'] for t in r['trace'])
        live[role] = r
        states[role],ends[role],fresh['proof'][role] = state,end,proof
    study.teach(h,row,live)
    if i>=48:
        return fresh
    changes = {k:v for k,v in live.items() if k!='base'}
    if changes:
        p = base.mechanics(i,original,constants)
        # Score each actor on its own uninterrupted offer and duration.
        for role,r in changes.items():
            item = base.comparison(i,dict(prior=r),dict(prior=ends[role]))
            phases = verify_motor(i,r,states[role],np.asarray(row[role]['shift']),p,play,sim)
            before = original['trace']
            prev = original['detections']
            j = base.check.check.difference(original,r,True)
            if j is None:
                assert original['detections']==r['detections']
            else:
                k = next(n for n,t in enumerate(before) if t['i']==j)
                t = before[k]['obs']['now']
                assert [x for x in prev if x['gate']['read']<=t]==[
                    x for x in r['detections'] if x['gate']['read']<=t]
            fresh[role] = dict(base.compact(item['prior'],r,phases),first_change=j)
    fresh.update(prior=ref['prior'],active=ref['active'],level=ref['level'],messages=row)
    for role,q in row.items():
        if role not in fresh:
            fresh[role] = fresh['active' if q['use']=='base' else q['use']]
    return fresh


def block(g):
    decisions = ROOT/f'decisions-{g}.json'
    source = base.ROOT/f'check-{g}.json.gz'
    files = [*study.inputs(),decisions,source,Path(__file__),Path(pair.__file__),Path(old.__file__)]
    data = json.loads(decisions.read_bytes())
    check = pair.read(source)
    for x in (data,check):
        assert src.pins(list(map(Path,x['pins'])))==x['pins']
    w,mean = study.load()
    banks = {k:motor.History() for k in study.ROLES}
    constants = old.archive.sim.constants()
    with pair.runtime() as (play,sim):
        rows = [record(j,banks,log,w,mean,r,constants,files,play,sim)
                for j,(log,r) in enumerate(zip(data['logs'],check['rows'],strict=True),6*g)]
    base.write(ROOT/f'check-{g}.json.gz',dict(rows=rows,simulation=sum(x['cpu'] for r in rows for x in
               r['proof'].values()),cpu=pair.cpu(),pins=src.pins(files)))


def results():
    files = [ROOT/f'check-{j}.json.gz' for j in range(9)]
    data = [pair.read(p) for p in files]
    assert all(src.pins(list(map(Path,d['pins'])))==d['pins'] for d in data)
    cases = [r for d in data for r in d['rows']]
    assert [r['i'] for r in cases]==list(range(52))
    rows = cases[:48]
    stats = base.summary(rows,ROLES)
    ref = stats['all']['active']
    a = stats['all']['retrieve']
    c = stats['all']['constant']
    diff = {k:base.difference(rows,k,'active') for k in study.ROLES}
    d = diff['retrieve']
    ok = (d['omit_best']>=2 and not d['displaced'] and a['height']>ref['height']
          and a['floor']>=ref['floor'] and a['strong']>=ref['strong']
          and a['measured']['rapid']<=ref['measured']['rapid'] and a['n']>c['n'])
    for r in rows[::6]:
        assert all(r[k]==r['active'] for k in study.ROLES)
    fit_cost = json.loads(trained.FIT.read_bytes())['cpu']
    files.extend([trained.FIT,Path(__file__)])
    out = dict(stats=stats,diff=diff,passes=ok,pins=src.pins(files),cpu=pair.cpu()+fit_cost+
               sum(d['simulation']+d['cpu'] for d in data))
    base.write(ROOT/'results.json.gz',out)


if __name__=='__main__':
    if sys.argv[1]=='results':
        results()
    else:
        block(int(sys.argv[1]))
