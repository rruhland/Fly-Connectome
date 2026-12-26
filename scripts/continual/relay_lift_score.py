"""CL1325. Replay revisions and pitch progress independently of the JS player."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import relay_lift as run,relay_train as fit,sliding_switch_score as parent
from .relay_lift import ROOT,ROLES
from .sliding_switch_score import report,sim,base,blend,skill
from .edge_play_score import STEP


def check(rows,g,policy):
    model = json.loads(blend.BANK.read_text())
    weights = np.array(policy['w'])
    motor = np.array(json.loads(run.MODEL.read_text())['weights'])[None]
    for r in rows:
        assert r['seed'] not in policy['training']
        origin = np.asarray(r['prefix']['origin'][1:4])/STEP
        revision = None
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
            info = t['relay']
            e = t['effect']
            if o and e['n']==1 and e['request'] and e['ratio'] is not None and revision is None:
                measured = e['ratio'] if run.MODE=='current' else o['ratio']
                revision = measured>.65,e['request']['time'],o['ratio']
            if info:
                assert revision and revision[0] and t['started'] and not t['stopped']
                h = 30*(revision[1]-t['obs']['now']-.5)
                assert abs(h-info['h'])<1.e-9
                raw = np.array(info['raw'])/STEP
                if n or x or here:
                    np.testing.assert_array_equal(raw,b)
                d = (fit.change(motor,h,revision[2],u[None],delta[None])[0] if h>=-9
                     else np.clip(raw-u,delta-8,delta+8))
                b = bound(u+d)
                np.testing.assert_array_equal(b,np.array(info['target'])/STEP)
                assert np.max(abs(now-old-delta))<=8
            elif revision and revision[0] and t['started'] and not t['stopped']:
                raise ValueError('Missing relay action')
            if n or x or here or info:
                np.testing.assert_array_equal(now,np.clip(origin+b,-34,34),err_msg=str((r['seed'],t['i'])))
            delta,old = now-old,now


def verify(job):
    mode,g = job
    with (patch.object(run,'MODE',mode),patch.multiple(parent,run=run,ROLES=ROLES),
          patch.object(skill,'check',check)):
        return parent.verify(g)


def first(traces,g,role):
    for j in range(8):
        seed = run.FIRST+9*g+j
        a,b = (traces[k,seed] for k in (role,'original'))
        assert a['prefix']==b['prefix']
        for i,(t,u) in enumerate(zip(a['trace'],b['trace'],strict=True)):
            assert t['obs']==u['obs'] and t['encoder']==u['encoder']
            if t['issued']!=u['issued']:
                assert t['relay']
                return dict(seed=seed,i=i)


def main():
    src = run.prior.ROOT/'results.json'
    old = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),src,
             Path(parent.__file__),run.MODEL,*map(Path,old['pins']),
             *map(Path,json.loads(run.MODEL.read_text())['pins'])}
    earlier = report.earlier
    modes = ('current','prior')
    groups = dict(original=[dict(r,role='original') for r in old['groups']['online']])
    waits = dict(original=old['waits']['online'])
    traces = {('original',r['seed']):r for g in range(4)
              for r in sim.play.read(run.prior.path(g)) if r['role']=='online'}
    d,holds,cpu = {},[],0.
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        for name in modes:
            jobs = [(name,g) for g in range(4)]
            records,held,h,a,c = earlier.panel.panel.collect(pool.map(verify,jobs),ROLES)
            cpu += c
            groups[name] = [dict(r,role=name) for r in records['online']]
            waits[name] = held['online']
            holds.extend(dict(r,role=name) for r in h)
            d[name] = a
            with patch.object(run,'MODE',name):
                files.update(run.path(g) for g in range(4))
                traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))})
            a['first'] = [first(traces,g,name) for g in range(4)]
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['trigger'] = [r['seed'] for r in rows if any(t.get('relay') for t in traces[name,r['seed']]['trace'])]
        print(name,s['all'],s['sustained'],flush=True)
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('current',k,groups,traces,waits)
                      for k in ('original','prior')}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
