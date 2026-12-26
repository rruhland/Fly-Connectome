"""CL1319. Verify motion conditioning and the transfer back to vision."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import momentum_play as run,sliding_switch_score as parent
from .momentum_play import ROOT,ROLES
from .sliding_switch_score import report,sim,base,blend,skill
from .edge_play_score import STEP


def check(rows,g,policy):
    model = json.loads(blend.BANK.read_text())
    weights = np.array(policy['w'])
    fitted = json.loads(run.momentum.WEIGHTS.read_text())['folds'][g//2]
    motor = np.array(fitted['weights'])[None]
    for r in rows:
        assert r['seed'] not in policy['training']
        origin = np.asarray(r['prefix']['origin'][1:4])/STEP
        assert r['seed'] not in fitted['training']
        response = None
        old = origin
        delta = np.zeros(3)
        for t in r['trace']:
            u = old-origin
            low,high = np.maximum(-34,u-8),np.minimum(34,u+8)
            def bound(z):
                return np.clip(np.floor(z+.5),low,high)
            n = t['readout']
            b = bound(u+np.array(n['change'])/STEP if n else u*.75)
            x = blend.old.point(t,old,origin,delta,None)
            m = t['blend']
            assert (m is None)==(x is None)
            if x:
                alpha = blend.fraction(t['effect']['ratio'],'fresh',model)
                a = blend.old.increment(x,True)
                np.testing.assert_allclose(x,m['x'],atol=1.e-10,rtol=0)
                np.testing.assert_allclose(a,m['change'],atol=1.e-9,rtol=0)
                assert abs(alpha-m['alpha'])<1.e-10
                np.testing.assert_array_equal(b,np.array(m['b'])/STEP)
                b = bound(b+alpha*(bound(u+a)-b))
            o = t['opening']
            here = bool(o and t['started'] and not t['stopped'])
            if here:
                h = 30*(o['time']-t['obs']['now']-.5)
                here = h>=-.5 and o['ratio']<.64
            if here:
                z = [1,np.tanh(.5*h-2),h/4-1,(o['ratio']-.52)/.06,np.mean(u)/20,np.mean(delta)/8]
                a = np.clip(np.floor(z@weights+.5),delta-7,delta+7)
                p = min(1,(.64-o['ratio'])/.06)
                b = bound(b+p*(bound(u+a)-b))
            now = np.array(t['issued'][1:4])/STEP
            info = t['momentum']
            active = o and t['started'] and not t['stopped'] and o['ratio']>.58
            if info:
                assert active
                if response is None:
                    response = np.array(n['weights'])[:,:3].sum(axis=1)
                np.testing.assert_allclose(response,info['response'],atol=1.e-10,rtol=0)
                raw = np.array(info['raw'])/STEP
                if n or x or here:
                    np.testing.assert_array_equal(raw,b)
                alpha = 0. if t['effect']['n'] else np.clip((o['ratio']-.58)/.06,0.,1.)
                assert abs(alpha-info['alpha'])<1.e-10
                d = run.momentum.changes(motor,h,o['ratio'],response,u[None],delta[None])[0]
                b = bound(raw+alpha*(u+d-raw))
                b = np.clip(b,u+delta-8,u+delta+8)
                np.testing.assert_array_equal(b,np.array(info['target'])/STEP)
                assert np.max(abs(now-old-delta))<=8
            elif active:
                raise ValueError('Missing intervention')
            if n or x or here or info:
                np.testing.assert_array_equal(now,np.clip(origin+b,-34,34),err_msg=str((r['seed'],t['i'])))
            delta,old = now-old,now


def verify(g):
    with patch.multiple(parent,run=run,ROLES=ROLES),patch.object(skill,'check',check):
        return parent.verify(g)


def first(traces,g,role,baseline):
    for j in range(8):
        seed = run.FIRST+9*g+j
        a,b = (traces[k,seed] for k in (role,baseline))
        assert a['prefix']==b['prefix']
        for i,(t,u) in enumerate(zip(a['trace'],b['trace'],strict=True)):
            assert t['obs']==u['obs'] and t['encoder']==u['encoder']
            if t['issued']!=u['issued']:
                assert t['momentum']
                return dict(seed=seed,i=i)


def turns(rows):
    def one(r):
        u = np.array([t['issued'][1:4] for t in r['trace']])/STEP
        d = np.diff(u,n=2,axis=0)
        return dict(seed=r['seed'],changed=sum(bool(t.get('momentum') and t['momentum']['alpha']) for t in r['trace']),
                    max=float(abs(d).max()),over=int((abs(d)>8).sum()),energy=float((d*d).sum()))
    return [one(r) for r in rows]


def main():
    earlier = report.earlier
    src = run.prior.ROOT/'results.json'
    old = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),src,
             ROOT/'PROTOCOL.md',Path(parent.__file__),*map(Path,old['pins']),*[run.path(g) for g in range(4)]}
    for f in (run.momentum.WEIGHTS,ROOT.parent/'cl1318_lift_reserve/results.json'):
        files.add(f)
        files.update(map(Path,json.loads(f.read_text())['pins']))
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),ROLES)
    start = process_time()
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    d['first'] = {}
    for k,name in zip(ROLES,('original',),strict=True):
        groups[name] = [dict(r,role=name) for r in old['groups'][k]]
        waits[name] = old['waits'][k]
        traces.update({(name,r['seed']):r for g in range(4)
                       for r in sim.play.read(run.prior.path(g)) if r['role']==k})
        d['first'][k] = [first(traces,g,k,name) for g in range(4)]
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['tracking'] = [report.inspect(traces[name,r['seed']],'clean') for r in rows]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['turns'] = turns([traces[name,r['seed']] for r in rows])
        s['prior'] = [traces[name,r['seed']]['optical_prior'] for r in rows]
        s['error'] = {k:float(np.mean([abs(p-r['level']) for p,r in zip(s['prior'],rows,strict=True)
                                       if r['offer'] in when]))
                      for k,when in dict(turn=[2,5],later=[1,3,4,6,7]).items()}
        print(name,s['all'],s['sustained'],flush=True)
    d['contrasts'] = dict(original=earlier.study.prior.audit.matched.contrast('online','original',groups,traces,waits))
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
