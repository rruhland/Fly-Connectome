"""CL1824. Verify joint retiming from the changing sensor receipts in every condition."""
import json
from pathlib import Path
import sys

import numpy as np

from . import time_play as study, load_play_score as compare
from .time_play import ROOT, trial, old, previous
from .load_play_score import base, checkup, pair, check, src
from .motion_reserve import STEP

ROLES = study.ROLES


def verify_retiming(e,state,u,q,x):
    # Separate rank-one updates from measured movements and issued joint changes.
    du = np.zeros((3,8))
    last = None
    a = state[:24].copy()
    P = state[24:].copy().reshape(24,24)
    for j,row in enumerate(e['frames']):
        k = e['r']['start']+j
        sense = q[k,6:9]
        delta = np.zeros(3) if last is None else sense-last
        error = delta-np.sum(a.reshape(3,8)*du,axis=1)
        if last is not None:
            for i in range(3):
                h = np.zeros(24)
                h[i*8:(i+1)*8] = du[i]
                gain = P@h
                d = gain/(1.+h@gain)
                a += d*(delta[i]-a@h)
                P -= np.outer(d,gain)
        body = a.reshape(3,8)[:,:3].sum(1)
        np.testing.assert_allclose(body,row['rateReadout']['body'],atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(sense,row['encoder'])
        current = u[k-1,1:4]-e['origin']
        v = du[:,0]/STEP
        fields = np.array([np.ones(3),np.clip((body-.45)/.32,-1.5,1.5),current/24.,v/8.,
                           (current-current.mean())/8.,np.clip((current+e['origin']-sense/STEP)/16.,-2.,2.),
                           delta/(8*STEP),np.clip(error/(2*STEP),-2.,2.)]).T
        def signal(ref):
            return (((x[j,2:]-ref[j,2:]).reshape(3,11)[:,:8])*fields).sum(1)
        np.testing.assert_allclose(signal(e['landing']),row['retime'],atol=1.e-8,rtol=0)
        np.testing.assert_allclose(signal(e['x0']),row['driveChange'],atol=1.e-8,rtol=0)
        du[:,1:] = du[:,:-1].copy()
        du[:,0] = (u[k,1:4]-u[k-1,1:4])*STEP
        last = sense


def grade(i,r,p,state,w,play,sim):
    e = pair.example(i,r,p,'active')
    e['x0'] = pair.fit.baseline(e)
    previous.features(e)
    x = previous.policy.values(e['landing'],e['trend'],w[None])
    u,q = play(p,e,x,state[None].copy(),detail=True)
    checkup.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e['tape'])
    np.testing.assert_allclose(q[0,:,:3],[t['measured'][1:4] for t in r['trace'][16:]],atol=1.e-8,rtol=0)
    verify_retiming(e,state,u[0],q[0],x[0])
    n,h = checkup.common.grade(sim,e,u)
    actual = sim(p,u,e['setup'])[0]
    np.testing.assert_allclose(actual[actual[:,3]>0,:5],np.array(e['r']['expected']).reshape(-1,5),
                               rtol=0,atol=1.e-7)
    return dict(phases=n[:,0],high_phases=h[:,0],floor=int(n.min()),strong=int(h.min()))


def one(i,files,constants,w,play,sim):
    out = dict(i=i,seed=study.FIRST+i,proof={})
    reference = None
    for role in ROLES if i<20 else ('erase',):
        with study.config(i,role,w) as mode:
            r,proof,end,state = old.verify(i,mode,files)
            out['proof'][role] = proof
            assert not proof['removed']
            if i>=20:
                assert r['level'] is None and not any(s['started'] for s in r['trace'])
                continue
            if reference is None:
                reference = r
                p = old.mechanics(i,r,constants)
                out['level'] = r['level']
            assert all(r[k]==reference[k] for k in ('angle','level','release_z','warm','idle','prefix','local_body'))
            first = check.check.difference(reference,r,True)
            if first is not None:
                instant = next(t['obs']['now'] for t in r['trace'] if t['i']==first)
                def early(x):
                    return [a for a in x['detections'] if a['gate']['read']<=instant]
                assert early(reference)==early(r)
            item = compare.record(i,role,r,end)
            a = grade(i,r,p,state,w[previous.ROLES.index(role)],play,sim)
            out[role] = dict(base.compact(item,r,a),first=first)
    return out


def block(g):
    files = [*study.inputs(),Path(__file__),*[Path(m.__file__) for m in (compare,base,old,pair,check,checkup)]]
    w = previous.weights()
    constants = old.archive.sim.constants()
    with pair.runtime() as (play,sim):
        rows = [one(i,files,constants,w,play,sim) for i in study.INDEX[4*g:4*g+4]]
    cost = sum(v['cpu'] for r in rows for v in r['proof'].values())
    base.write(ROOT/f'check-{g}.json.gz',dict(rows=rows,cpu=pair.cpu(),simulation=cost,pins=src.pins(files)))

def difference(rows,k,ref):
    y,z = [np.array([r[j]['n'] for r in rows]) for j in (k,ref)]
    d = y-z
    return dict(delta=d.tolist(),omit_best=int(d.sum()-max(d)),gain=int(d.clip(min=0).sum()),
                loss=-int(d.clip(max=0).sum()),displaced=int(((y==0)&(z>0)).sum()))


def results():
    files = [ROOT/f'check-{g}.json.gz' for g in range(6)]
    data = [pair.read(p) for p in files]
    assert all(src.pins(list(map(Path,d['pins'])))==d['pins'] for d in data)
    rows = [r for d in data for r in d['rows']]
    assert [r['i'] for r in rows]==list(study.INDEX)
    rows = rows[:20]
    samples = dict(all=rows,broad=rows[:12],desk=rows[12:],weak=[r for r in rows if r['level']<.7],
                   lively=[r for r in rows if r['level']>.7])
    stats = {k:{role:base.total(s,role) for role in ROLES} for k,s in samples.items()}
    diffs = {k:{ref:difference(rows,k,ref) for ref in ROLES} for k in ROLES}
    passed = {}
    b = stats['all']['landing']
    for k,a in stats['all'].items():
        d = diffs[k]['landing']
        timing = a['strong']>=b['strong'] and a['floor']>=b['floor']
        x = [a[v]['rapid']-b[v]['rapid'] for v in ('measured','issued')]
        ok = timing and not d['displaced']
        passed[k] = dict(power=ok and d['omit_best']>0 and max(x)<=0,
                         smooth=ok and a['n']>=b['n'] and a['high']>=b['high'] and max(x)<0 and
                         a['measured']['jerk']<=b['measured']['jerk'])
    out = dict(stats=stats,diff=diffs,passes=passed,pins=src.pins(files+[Path(__file__)]),
               cpu=pair.cpu()+sum(d['cpu']+d['simulation'] for d in data))
    base.write(ROOT/'results.json.gz',out)


if __name__=='__main__':
    if sys.argv[1]=='results':
        results()
    else:
        block(int(sys.argv[1]))
