"""CL087. Rebuild online decisions from incoming and first outgoing camera packets."""
from pathlib import Path
import sys
import numpy as np
from . import live_impulse as job,live_roll_score as audit
from .live_impulse import base,sensor,ROLES,ROOT,_read,_write,digest


def packets(g):
    for pi,p in enumerate(g['points']):
        for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
            yield pi,p,k,w,c


def compare(before,after):
    opening = audit.compare(before,after)
    for n,(u,v) in enumerate(zip(packets(before),packets(after))):
        pi,p,k,w,c = u
        pj,q,j,z,d = v
        assert (pi,k,p['card'],p['shot'])==(pj,j,q['card'],q['shot'])
        assert w['t']==z['t'] and w['ticks'][0]==z['ticks'][0]
        t = w['t']
        assert p['actions'][:t]==q['actions'][:t]
        if before['impulse']['choices'][n]!=after['impulse']['choices'][n]:
            x,y = c['legal'],d['legal']
            return dict(**opening,change=n,leg=k,won_before=x,won_after=y,net=int(y)-int(x))
        assert c['legal']==d['legal'] and w['ticks']==z['ticks']
    assert before['impulse']['choices']==after['impulse']['choices']
    assert before['returns']==after['returns']
    return dict(**opening,change=None,leg=None,won_before=None,won_after=None,net=0)


def replay(arm,shift,role,g,prior,F,bank,limits):
    state = 0. if role=='reset' else prior
    record = g['impulse']
    assert record['before']==state
    choices,updates,leads = [],[],[]
    commands = 0
    for n,(pi,p,k,w,c) in enumerate(packets(g)):
        assert c['eligibility']['program']==1 and w['t']==c['onset']
        tick = {name:np.asarray(v) for name,v in w['ticks'][0].items()}
        motions = base.motion(F,tick,limits,bank,state)
        count = len(w['ticks'])
        actual = np.array(p['actions'][w['t']:w['t']+count])
        expected = np.zeros((count,6))
        expected[:min(count,len(motions)),:5] = motions[:count]
        np.testing.assert_allclose(expected,actual,atol=1.e-10,rtol=0.)
        commands += count
        choices.append(state)
        if not w.get('outgoing'):
            continue
        first = w['outgoing'][0]
        assert first[0]>=w['t']+count and first[1][4]>.85
        r = sensor.observe(arm,shift,w['ticks'],w['t'],[first])
        updates.append([n,first[0],r])
        if r['estimate'] is not None:
            if k+1<len(p['windows']):
                lead = p['windows'][k+1]['t']-first[0]
                assert lead>0
                leads.append(lead)
            if role!='zero' and not state:
                state = .12 if r['estimate']>0 else (-.12 if r['estimate']<0 else 0.)
    assert choices==record['choices'] and updates==record['updates'] and record['after']==state
    return dict(before=record['before'],after=state,commands=commands,
                seen=sum(r['estimate'] is not None for _,_,r in updates),
                leads=leads,active=sum(x!=0 for x in choices))


def group(slot,role,files,arm,shift,F,bank,limits):
    from scripts.experimental import tt462_streak_match as match
    folder = job.folder(slot,role)
    plan,meta,geo = [folder/name for name in ('protocol.json','fixed.json','geometry.json')]
    files.update([meta,geo,plan])
    p = _read(plan)
    assert p==job.protocol(slot,role)
    assert all(digest(k)==h for k,h in p['pins'].items())
    r = _read(meta)
    assert r['protocol']==digest(plan) and len(r['files'])==4
    games,checks = [],[]
    state = 0.
    for i,sig in enumerate(r['files']):
        path = folder/f'fixed-{i:02}.json.gz'
        assert sig==digest(path)
        g = _read(path)
        assert g['protocol']==r['protocol'] and g['start']==g['end']==p['start'] and g['complete']
        assert digest(folder/f'grip-{i:02}.npz')==g['impulse']['grip']
        assert match.verify_stream(g,p['deck'],i)==r['stats']['scores'][i]
        a = replay(arm,shift,role,g,state,F,bank,limits)
        state = a['after']
        games.append(g)
        checks.append(a)
    return games,checks,_read(geo),r['cpu']


def assess(panels,matched):
    a = panels['carry']
    out = {}
    for key,minimum,tools in [('zero',4,3),('reset',2,2)]:
        ref = panels[key]
        contrasts = matched[key]
        gains = sum(r['net']>0 for r in contrasts)
        losses = sum(r['net']<0 for r in contrasts)
        positive = sum(x>y for x,y in zip(a['by_twist'],ref['by_twist'],strict=True))
        passed = (a['total']>=ref['total']+minimum and a['median']>=ref['median'] and
                  a['zeros']<=ref['zeros'] and positive>=tools and gains-losses>=2)
        out[key] = dict(passed=passed,gained=gains,lost=losses,positive=positive,
                        changed=sum(r['change'] is not None for r in contrasts))
    return out


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    arm = body.Arm()
    limits_file = base.deck.live_wing.w.m.cap.DATA
    files = {Path(__file__),Path(audit.__file__),Path(body.__file__),body.MODEL,F.BANK,limits_file}
    with np.load(F.BANK) as f,np.load(limits_file) as g,np.load(sensor.entry.DATA) as v:
        bank,limits,shift = dict(f),g['limits'],v['shift']
    games,checks = [{r:[] for r in ROLES} for _ in range(2)]
    cpu = 0.
    for slot in range(4):
        geometry = []
        for role in ROLES:
            items,receipts,geo,time = group(slot,role,files,arm,shift,F,bank,limits)
            games[role].extend(items)
            checks[role].extend(receipts)
            cpu += time
            geometry.append(geo)
        assert geometry[0]==geometry[1]==geometry[2]
    panels = {r:audit.summarize(games[r]) for r in ROLES}
    matched = {r:[compare(u,v) for u,v in zip(games[r],games['carry'],strict=True)] for r in ROLES[1:]}
    return dict(panels=panels,criteria=assess(panels,matched),matched=matched,checks=checks,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['criteria'],out['cpu'])
    for k,v in out['panels'].items():
        print(k,{key:w for key,w in v.items() if key not in ('movement','bounce')})
