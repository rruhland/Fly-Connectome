"""CL1442. Independently rebuild each joint receipt and audit the transient."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import as_placed_score as prior, renew_motion as run
from .renew_motion import ROOT,PANELS,MODES
from . import renew_lift_score as screen
from .next_flight_score import STEP,player,pitch,export,portable,study
from .next_flight_score import run as original


def follow(model,clock,body,u,v,ratio,speed):
    # Re-express the original continuation head relative to the new crossing.
    h,p = clock
    saved = model.period
    model.period = p
    delta,_ = model.propose(h-p,ratio,speed,body,np.zeros(3),u,v,.62)
    model.period = saved
    return np.array(delta)


def check(rows,g,policy):
    training = json.loads(pitch.WEIGHTS.read_text())['training']
    profile = original.arm.Profile()
    seen = {}
    for r in rows:
        model = pitch.Motor()
        clock = screen.Clock()
        assert r['seed'] not in training and r['seed'] not in player.policy()['training']
        assert r['local_center'] and abs(r['local_ms']-40.)<1.e-9
        body = original.state(profile)
        np.testing.assert_allclose(body,r['local_body'],atol=1.e-10,rtol=0)
        origin = np.array(r['prefix']['origin'][1:4])/STEP
        u = v = np.zeros(3)
        revision = None
        for t in r['trace']:
            n,e,o = t['choice'],t['effect'],t['opening']
            assert bool(n)==bool(o and t['started'] and not t['stopped'])
            now = np.array(t['issued'][1:4])/STEP-origin
            c = clock.read(t)
            log = t.get('renewed')
            assert bool(c)==bool(log)
            if n:
                if revision is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'],e['ratio']
                speed = o['rise']/o['ratio']
                at,ratio = revision or (o['time']+2*speed*(.55-o['ratio'])/study.fit.fit.G,.55)
                h = 30*(at-t['obs']['now']-.5)
                model.revised = revision is not None
                delta,blend = model.propose(h,ratio,speed,body,np.zeros(3),u,v,.62)
                assert (model.period is None)==(n['period'] is None)
                np.testing.assert_allclose([h,h+(model.period or 0),ratio,*body,blend],
                                           [n['originalH'],n['h'],n['ratio'],*n['body'],n['blend']],atol=1.e-9,rtol=0)
                np.testing.assert_array_equal(u+delta,np.clip(np.array(n['target'])/STEP,-34,34))
                if c:
                    np.testing.assert_allclose(c,[log['h'],log['p']],atol=1.e-9,rtol=0)
                    assert log['seen']==clock.seen
                    delta = follow(model,c,body,u,v,ratio,speed)
                    np.testing.assert_array_equal(np.clip(u+delta,-34,34),np.array(log['target'])/STEP)
                np.testing.assert_array_equal(now,np.clip(origin+np.clip(u+delta,-34,34),-34,34)-origin)
            else:
                np.testing.assert_array_equal(now,u)
            v,u = now-u,now
        data = export.convert(r)
        if data['active'] is not None:
            tape,_ = portable.arc.report.native(data)
            # The export adds 100 + 4 * offer seconds and converts angles
            # to radians. Verify its contents numerically. Identify repeated
            # motions before those lossy conversions using public receipts.
            token = identity(r,tape)
            if token not in seen:
                profile.follow(tape,learn=player.MODE!='frozen')
                seen[token] = r['seed']


def identity(r,tape=None):
    rows = [s for s in r['trace'] if s['started']]
    origin = r['prefix']['origin'][1:4]
    direct = [(1000*(s['obs']['now']-rows[0]['obs']['now']),
               np.subtract(s['issued'][1:4],origin),
               np.subtract(s['encoder'],rows[0]['encoder'])) for s in rows]
    if tape is not None:
        def matrix(data):
            return [[at,*u,*q] for at,u,q in data]
        np.testing.assert_allclose(matrix(tape),matrix(direct),rtol=0,atol=1.e-9)
    return run.arm.fingerprint(direct)


def repeated(traces):
    out = []
    for g in range(4):
        seen = {}
        for i,r in traces.items():
            if r['g']!=g or not any(t['started'] for t in r['trace']):
                continue
            token = identity(r)
            if token in seen:
                out.append([seen[token],i])
            seen[token] = i
    return out


def audit(panel,mode):
    proxy = SimpleNamespace(**vars(run.original))
    proxy.condition = lambda m:run.condition(panel,m)
    with patch.multiple(prior,run=proxy,ROOT=ROOT/panel),patch.object(prior.score,'check',check):
        prior.audit(mode)


def first_change(x,y):
    assert all(x[k]==y[k] for k in ('x','warm','idle','prefix','local_body','cue','estimate'))
    for i,(s,t) in enumerate(zip(x['trace'],y['trace'])):
        assert s['obs']==t['obs'] and s['encoder']==t['encoder']
        if s['issued']!=t['issued']:
            assert 'renewed' in s
            return i
    assert len(x['trace'])==len(y['trace'])
    return None


def behavior(stats,traces):
    return dict(repeated=repeated(traces),renewed=[i for i,r in traces.items() if any('renewed' in t for t in r['trace'])],
                triples=[i for i,n in stats['runs'].items() if n>=3],
                later=[i for i,n in stats['runs'].items() if n>=4],
                profiles=[len({tuple(r['local_body']) for r in traces.values() if r['g']==g}) for g in range(4)])


def main(modes):
    start = process_time()
    src = screen.ROOT/'results.json'
    files = {src,Path(__file__),Path(run.__file__),Path(__file__).with_name('renew_motion.cjs'),
             ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins'])}
    results,cpu = {},0.
    for panel in PANELS:
        ref = screen.PANELS[panel]
        data,traces,changes = {},{},{}
        for mode in modes:
            a,x,c = prior.fixed.load(ROOT/panel/mode,files)
            b,y,_ = prior.fixed.load(ref/mode,files)
            cpu += c
            changes[mode] = {i:first_change(r,y[i]) for i,r in x.items() if not r['offer']}
            a.update(behavior(a,x))
            assert (a['profiles']==[1]*4)==(mode=='frozen')
            if mode=='frozen':
                for i,r in x.items():
                    if not r['offer']:
                        assert r==traces['vision'][i]
            data[mode] = dict(active=a,original=b,contrast=prior.fixed.contrast(a,b,x,y))
            traces[mode] = x
            print(panel,mode,a['hits'],a['reached'],a['room'],a['stage'],a['opening'],a['triples'],flush=True)
        paired = prior.fixed.contrast(*(data[m]['active'] for m in MODES),
                                      *(traces[m] for m in MODES)) if 'frozen' in modes else None
        results[panel] = dict(comparisons=data,first_change=changes,paired=paired)
    out = dict(results=results,cpu=cpu+process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/('results.json' if 'frozen' in modes else 'online.json')).write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['cpu'])


if __name__=='__main__':
    if len(sys.argv)>2:
        audit(*sys.argv[1:])
    else:
        main(MODES if len(sys.argv)==1 else ('vision',))
