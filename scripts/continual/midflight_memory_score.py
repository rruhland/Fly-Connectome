"""CL1459. Independent Python joint model updated in issued order."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import midflight_memory as candidate, renew_motion_score as base
from .midflight_memory import ROOT,MODES
from .renew_motion_score import STEP,pitch,player,study,screen,prior,PANELS
from .signed_effect import History


def history(rows):
    profile = base.original.arm.Profile()
    memory = History()
    memory.shared = base.original.arm.Profile().model
    training = set(json.loads(pitch.WEIGHTS.read_text())['training'])|set(player.policy()['training'])
    for r in rows:
        assert r['seed'] not in training and r['local_center'] and abs(r['local_ms']-40.)<1.e-9
        o = np.array(r['prefix']['origin'][1:4])
        memory.begin()
        body = base.original.state(profile)
        np.testing.assert_allclose(r['local_body'],body,atol=1.e-9,rtol=0)
        revision = None
        motor = pitch.Motor()
        clock = screen.Clock()
        u = v = np.zeros(3)
        for t in r['trace']:
            now = (np.array(t['issued'][1:4])-o)/STEP
            n,e,start = t['choice'],t['effect'],t['opening']
            assert bool(n)==bool(start and t['started'] and not t['stopped'])
            c = clock.read(t)
            log = t.get('renewed')
            assert bool(c)==bool(log)
            if n:
                if revision is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'],e['ratio']
                speed = start['rise']/start['ratio']
                at,ratio = revision or (start['time']+2*speed*(.55-start['ratio'])/study.fit.fit.G,.55)
                h = 30*(at-t['obs']['now']-.5)
                motor.revised = revision is not None
                body = memory.shared.w.reshape(3,8)[:,:3].sum(1).tolist()
                delta,blend = motor.propose(h,ratio,speed,body,np.zeros(3),u,v,.62)
                assert (motor.period is None)==(n['period'] is None)
                np.testing.assert_allclose([h,h+(motor.period or 0),ratio,*body,blend],
                                           [n['originalH'],n['h'],n['ratio'],*n['body'],n['blend']],atol=1.e-9,rtol=0)
                np.testing.assert_array_equal(u+delta,np.clip(np.array(n['target'])/STEP,-34,34))
                if c:
                    np.testing.assert_allclose(c,[log['h'],log['p']],atol=1.e-9,rtol=0)
                    assert log['seen']==clock.seen
                    delta = base.follow(motor,c,body,u,v,ratio,speed)
                    np.testing.assert_array_equal(np.clip(u+delta,-34,34),np.array(log['target'])/STEP)
                np.testing.assert_array_equal(now,np.clip(o/STEP+np.clip(u+delta,-34,34),-34,34)-o/STEP)
            else:
                np.testing.assert_array_equal(now,u)
            if t['started']:
                memory.observe(t['encoder'])
                memory.accept(now*STEP)
            v,u = now-u,now
        data = base.export.convert(r)
        if data['active'] is not None:
            tape,_ = base.portable.arc.report.native(data)
            base.identity(r,tape)
            profile.follow(tape)
        np.testing.assert_allclose(memory.shared.w,profile.model.w,atol=1.e-10,rtol=0)
        np.testing.assert_allclose(memory.shared.p,profile.model.p,atol=1.e-10,rtol=0)


def audit(panel,mode):
    def check(rows,g,policy):
        history(rows)
    with candidate.setting(mode),patch.multiple(base,ROOT=ROOT/mode,check=check):
        base.audit(panel,'vision')


def first_change(x,y,table):
    for k in ('x','warm','idle','prefix','cue','estimate'):
        assert x[k]==y[k],k
    if table:
        assert x['local_body']==y['local_body']
    active = 0
    for i,(s,t) in enumerate(zip(x['trace'],y['trace'])):
        assert s['obs']==t['obs'] and s['encoder']==t['encoder']
        if s['issued']!=t['issued']:
            assert s['started'] and (not table or active>=2)
            return dict(index=i,earlier=active,ms=round(s['obs']['now']*1000,3))
        active += int(s['started'])
    assert len(x['trace'])==len(y['trace'])
    return None


def used(r):
    """Recompute that receipt alone, withholding only within-movement feedback."""
    motor = pitch.Motor()
    o = np.array(r['prefix']['origin'][1:4])/STEP
    u = v = np.zeros(3)
    rows = []
    revised = False
    for i,t in enumerate(r['trace']):
        n,e = t['choice'],t['effect']
        y = np.array(t['issued'][1:4])/STEP-o
        if n:
            revised |= e['n']==1 and e['request'] is not None and e['ratio'] is not None
            motor.revised = revised
            speed = t['opening']['rise']/t['opening']['ratio']
            def receipt(body):
                delta,_ = motor.propose(n['originalH'],n['ratio'],speed,body,np.zeros(3),u,v,.62)
                if t.get('renewed'):
                    log = t['renewed']
                    delta = base.follow(motor,(log['h'],log['p']),body,u,v,n['ratio'],speed)
                return np.clip(o+np.clip(u+delta,-34,34),-34,34)-o
            np.testing.assert_array_equal(receipt(n['body']),y)
            old = receipt(r['local_body'])
            if not np.array_equal(y,old):
                rows.append(dict(tick=i,ms=1000*t['obs']['now'],counts=(y-old).tolist()))
        v,u = y-u,y
    return rows


def main(modes):
    start = process_time()
    src = base.ROOT/'results.json'
    files = {src,Path(__file__),Path(candidate.__file__),Path(candidate.__file__).with_suffix('.cjs'),
             Path(__file__).with_name('signed_effect.py'),Path(__file__).with_name('position_response.cjs'),
             ROOT/'PROTOCOL.md',ROOT/'FOLLOWUP.md',*map(Path,json.loads(src.read_text())['pins'])}
    data,cpu = {},0.
    for panel in PANELS:
        between,b,_ = prior.fixed.load(base.ROOT/panel/'vision',files)
        frozen,f,_ = prior.fixed.load(base.ROOT/panel/'frozen',files)
        reports,traces = {},{}
        for m in modes:
            a,x,c = prior.fixed.load(ROOT/m/panel/'vision',files)
            cpu += c
            a.update(base.behavior(a,x))
            assert not a['repeated']
            first = {i:first_change(r,b[i],m=='table') for i,r in x.items() if not r['offer']}
            state = {}
            for i,r in x.items():
                n = [t['choice']['body'] for t in r['trace'] if t['choice']]
                if n:
                    state[i] = dict(used=used(r),changed=sum(u!=n[0] for u in n),reads=len(n),
                                    max_delta=float(np.abs(np.array(n)-n[0]).max()))
            reports[m] = dict(active=a,first=first,state=state,between=prior.fixed.contrast(a,between,x,b),
                              frozen=prior.fixed.contrast(a,frozen,x,f))
            if m=='generic':
                reports[m]['carry'] = prior.fixed.contrast(reports['table']['active'],a,traces['table'],x)
            traces[m] = x
            print(panel,m,a['hits'],a['reached'],a['room'],a['opening'],a['stage'],flush=True)
        data[panel] = reports
    out = dict(results=data,cpu=cpu+process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)>2:
        audit(*sys.argv[1:])
    else:
        main(MODES if len(sys.argv)==1 else ('table',))
