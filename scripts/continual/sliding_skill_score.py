"""CL1295. Replay the optical memory, motor feedback and every changed receipt."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import sliding_skill as run, sliding_drop_score as old
from .sliding_drop_score import report,sim,blend,base
from .sliding_fit import ROOT,BANK
from .edge_play_score import STEP


def check(rows,g,policy=None):
    model = json.loads(blend.BANK.read_text())
    policy = policy or json.loads(BANK.read_text())['folds'][g//2]
    weights = np.array(policy['w'])
    for r in rows:
        assert r['seed'] not in policy['training']
        origin = np.asarray(r['prefix']['origin'][1:4])/STEP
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
            if n or x or here:
                np.testing.assert_array_equal(now,np.clip(origin+b,-34,34),err_msg=str((r['seed'],t['i'])))
            delta,old = now-old,now


def verify(g):
    def audit(rows):
        check(rows,g)
    with patch.object(old,'run',run),patch.object(blend,'check',audit):
        return old.verify(g)


def main():
    earlier = report.earlier
    src = run.prior.ROOT/'results.json'
    prior = json.loads(src.read_text())
    files = {src,Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(run.fit.__file__),BANK,run.fit.SOURCE,ROOT/'PROTOCOL.md',*map(Path,prior['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),run.ROLES)
    start = process_time()
    groups['base'] = [dict(r,role='base') for r in prior['groups']['online']]
    waits['base'] = prior['waits']['online']
    traces = {(k,r['seed']):r for k,m in [('online',run),('base',run.prior)] for g in range(4)
              for r in sim.play.read(m.path(g)) if r['role']=='online'}
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        s['tracking'] = [report.inspect(traces[name,r['seed']],'clean') for r in groups[name]]
        s['rooms'] = [base.count([r for r in groups[name] if r['group']==g]) for g in range(4)]
        s['second'] = [r['seed'] for r in groups[name] if r['active'][1:2]==[True]]
        print(name,s['all'],s['second'],s['sustained'])
    d['motion'] = earlier.study.prior.audit.matched.contrast('online','base',groups,traces,waits)
    d['first'] = []
    for g in range(4):
        for j in range(8):
            seed = run.FIRST+9*g+j
            a,b = [traces[k,seed] for k in ('online','base')]
            assert a['prefix']==b['prefix']
            diff = next((i for i,(t,u) in enumerate(zip(a['trace'],b['trace'])) if t['issued']!=u['issued']),None)
            if diff is not None:
                assert j and a['optical_prior']<.64
                assert all(t['obs']==u['obs'] and t['encoder']==u['encoder']
                           for t,u in zip(a['trace'][:diff+1],b['trace'][:diff+1]))
                d['first'].append([seed,diff])
                break
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
