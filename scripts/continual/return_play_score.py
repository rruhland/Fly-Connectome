"""CL1386. Verify public commands (adapted from CL1335) and whole histories."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import return_play as run, rebound_play_score as verify, paired_turns as paired
from .return_play import ROOT
from .lift_choice_score import blend,fit,STEP


def check(rows,g,policy):
    model = json.loads(blend.BANK.read_text())
    trained = json.loads(fit.MODEL.read_text())
    assert trained['motor']==json.loads(fit.fit.MODEL.read_text())['best']
    motor = fit.make(trained['motor'])
    weights = np.array(trained['w'])[None]
    training = json.loads(fit.fit.MODEL.read_text())['training']
    assert trained==run.policy()
    prior = .62
    w = np.array(trained['transition'])
    for r in rows:
        assert prior==r['material_prior']
        cue = prior if run.MODE=='carry' else .62
        lesson = run.memory.observe(r['detections'],[(t['obs']['now'],t['encoder']) for t in r['trace']])
        assert lesson==r['material_lesson']
        prior = run.memory.update(prior,lesson)
        i = 0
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
                ratio = .55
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
                    change = np.zeros(3)
                a = np.array([1.,h,np.clip((ratio-.61)/.09,-2.,2.),(speed-2.1)/.35,np.clip((cue-.62)/.11,-1,1)])
                amount = 1/(1+np.exp(-np.clip(a@w[:5],-35,35))) if run.MODE!='early' else float(i<8)
                i += 1
                assert abs(note['blend']-amount)<1.e-10
                back = -u*w[5]+delta*w[6]-np.mean(u)*w[7]
                v = np.floor(amount*change+(1-amount)*back+.5)
                change = np.clip(v,np.maximum(-8,delta-7),np.minimum(8,delta+7))
                b = bound(u+change)
                np.testing.assert_array_equal(b,np.array(note['target'])/STEP)
            now = np.array(t['issued'][1:4])/STEP
            if n or x or active:
                np.testing.assert_array_equal(now,np.clip(origin+b,-34,34),err_msg=str((r['seed'],t['i'])))
            delta,old = now-old,now


def audit(name):
    with patch.multiple(verify,run=run,ROOT=ROOT,check=check):
        verify.audit(name)


def expiry(r):
    block = paired.extract(r)
    if not block:
        return None
    o = np.array(r['prefix']['origin'])
    last = block[-1]['i']
    row = [s for s in r['trace'] if s['i']>=last][:16]
    u = np.array([s['issued'] for s in row])
    q = np.array([s['measured'] for s in row])
    return dict(issued=float(np.mean(abs(u[0,1:4]-o[1:4]))/STEP),
                measured=float(np.mean(abs(q[0,1:4]-block[0]['measured'][1:4]))/STEP),
                path=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()),
                movement=float(np.max(abs(q-q[0]))),duration=len(row)-1,
                flips=paired.measure(block,'measured')['counts']['arm']['fast'])


def main():
    with patch.multiple(verify,run=run,ROOT=ROOT,check=check):
        for name in run.MODES:
            if not (ROOT/name/'audit.json').exists():
                verify.audit(name)
        verify.summarize(('carry','neutral'))
    t = process_time()
    path = ROOT/'results.json'
    d = json.loads(path.read_text())
    src = run.source.ROOT/'results.json'
    fitfile = run.drive.ROOT/'results.json'
    old = json.loads(src.read_text())
    files = {Path(__file__),src,fitfile,Path(verify.__file__),Path(paired.__file__),ROOT/'early/audit.json'}
    for x in (old,json.loads(fitfile.read_text())):
        d['pins'].update(x['pins'])
    early = json.loads((ROOT/'early/audit.json').read_text())
    d['pins'].update(early['pins'])
    d['cpu'] += early['cpu']
    d['groups']['early'] = [dict(r,role='early') for r in early['records']]
    d['waits']['early'] = early['waits']
    d['groups']['previous'] = [dict(r,role='previous') for r in old['groups']['neutral']]
    d['waits']['previous'] = old['waits']['neutral']
    traces = {}
    for name in d['groups']:
        folder = run.source.ROOT/'neutral' if name=='previous' else ROOT/name
        traces.update({(name,r['seed']):r for g in range(4)
                       for r in verify.sim.play.read(folder/f'part-{g}.json.gz')})
    for g in range(4):
        seed = run.FIRST+9*g
        a = traces['carry',seed]
        for name in ('previous','early'):
            b = traces[name,seed]
            assert all(a[k]==b[k] for k in ('prefix','warm','idle','cue','x'))
            for x,y in zip(a['trace'],b['trace'],strict=True):
                assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                if x['issued']!=y['issued']:
                    break
    earlier = verify.report.earlier
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        stats = earlier.study.panel.summarize(d['groups'],d['waits'],traces)
    for name,s in stats.items():
        rows = d['groups'][name]
        s['rooms'] = [verify.results.base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:verify.results.base.count([r for r in rows if r['offer'] in ids]) for k,ids in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        s['end'] = [v for r in rows if (v:=expiry(traces[name,r['seed']])) is not None]
        print(name,s['all'],s['sustained'])
    d['statistics'] = stats
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('carry',k,d['groups'],traces,d['waits'])
                      for k in stats if k!='carry'}
    d['pins'].update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    for p,h in d['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==h,p
    d['cpu'] += process_time()-t
    path.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
