"""CL1335. Verify public revision timing, state, motor increments and closed-loop effects."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import lift_choice as run, lift_choice_fit as fit, energy_play_score as panel
from .lift_choice import MODES,ROOT
from .energy_play_score import report,sim,base,blend,STEP


def check(rows,g,policy):
    model = json.loads(blend.BANK.read_text())
    trained = json.loads(fit.MODEL.read_text())
    assert trained['motor']==json.loads(fit.fit.MODEL.read_text())['best']
    motor = fit.make(trained['motor'])
    weights = np.array(trained['w'])[None]
    training = json.loads(fit.fit.MODEL.read_text())['training']
    for r in rows:
        assert r['seed'] not in training
        origin = np.asarray(r['prefix']['origin'][1:4])/STEP
        body = revision = None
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
            active = bool(o and t['started'] and not t['stopped'])
            note,e = t['choice'],t['effect']
            assert bool(note)==active,(r['seed'],t['i'],note,active)
            if active:
                if body is None:
                    body = np.array(n['weights'])[:,:3].sum(axis=1)
                if not revision and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'],e['ratio']
                speed = o['rise']/o['ratio']
                ratio = .55 if run.MODE=='fixed' else o['ratio']
                time = o['time']+2*speed*(ratio-o['ratio'])/fit.fit.G
                if revision:
                    time,ratio = revision
                h = 30*(time-t['obs']['now']-.5)
                np.testing.assert_allclose(body,note['body'],atol=1.e-10,rtol=0)
                assert abs(h-note['h'])<1.e-9 and ratio==note['ratio']
                raw = np.array(note['raw'])/STEP
                if n or x:
                    np.testing.assert_array_equal(raw,b)
                if h>=-10:
                    assert abs(fit.allocation(weights,h,ratio,speed)[0]-note['alpha'])<1.e-10
                    change = motor(weights,h,ratio,speed,body,origin,u[None],delta[None])[0]
                else:
                    assert note['alpha'] is None
                    change = np.clip(raw-u,delta-8,delta+8)
                b = bound(u+change)
                np.testing.assert_array_equal(b,np.array(note['target'])/STEP)
            now = np.array(t['issued'][1:4])/STEP
            if n or x or active:
                np.testing.assert_array_equal(now,np.clip(origin+b,-34,34),err_msg=str((r['seed'],t['i'])))
            delta,old = now-old,now


def audit(name):
    with patch.multiple(panel,run=run,ROOT=ROOT,check=check,fit=fit):
        panel.audit(name)


def main():
    sources = [run.prior.ROOT/'results.json',fit.MODEL,fit.fit.ROOT/'results.json']
    files = {*sources,Path(__file__),Path(panel.__file__),*(Path(p) for s in sources for p in json.loads(s.read_text())['pins'])}
    earlier = report.earlier
    old = json.loads(sources[0].read_text())
    traces,groups,waits,d,holds,cpu = {},{},{},{},[],0.
    for name in MODES:
        path = ROOT/name/'audit.json'
        if not path.exists():
            audit(name)
        a = json.loads(path.read_text())
        files.add(path)
        for p,digest in a['pins'].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==digest
            files.add(Path(p))
        cpu += a['cpu']
        groups[name] = [dict(r,role=name) for r in a['records']]
        waits[name] = a['waits']
        holds.extend(dict(r,role=name) for r in a['holds'])
        with patch.object(run,'MODE',name):
            traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))})
    start = process_time()
    groups['original'] = [dict(r,role='original') for r in old['groups']['online']]
    waits['original'] = old['waits']['online']
    traces.update({('original',r['seed']):r for g in range(4) for r in sim.play.read(run.prior.path(g))
                   if r['role']=='online'})
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        print(name,s['all'],s['sustained'],s['pairs'],flush=True)
    for g in range(4):
        seed = run.FIRST+g*9
        assert traces['online',seed]==traces['fixed',seed]
        a,b = [traces[k,seed] for k in ('online','original')]
        assert a['prefix']==b['prefix']
        for x,y in zip(a['trace'],b['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            if x['issued']!=y['issued']:
                break
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                      for k in ('fixed','original')}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1] in MODES:
        audit(sys.argv[1])
    else:
        main()
