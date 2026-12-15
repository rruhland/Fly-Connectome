"""CL098. Reconstruct public adaptation and compare intact native games."""
from pathlib import Path
import sys
import numpy as np
from . import live_blade as job, live_impulse_score as prev
from .live_blade import ROOT,ROLES,_read,_write,digest


def branch(slot):
    choices = _read(job.folder(slot,'online')/'choices.json')
    return any(c['high']!=c['frozen_high'] for g in choices for c in g)


def compare(old,new):
    a,choices = old
    b,other = new
    opening = prev.audit.compare(a,b)
    for j,(u,v) in enumerate(zip(prev.packets(a),prev.packets(b))):
        i,p,k,w,c = u
        h,q,l,z,d = v
        assert (i,k,p['card'],p['shot'])==(h,l,q['card'],q['shot'])
        assert w['t']==z['t'] and w['ticks'][0]==z['ticks'][0]
        t = w['t']
        assert p['actions'][:t]==q['actions'][:t]
        if (choices[j]['high']!=other[j]['high'] or a['impulse']['choices'][j]!=b['impulse']['choices'][j]):
            return dict(**opening,change=j,leg=k,won_before=c['legal'],won_after=d['legal'],
                        net=int(d['legal'])-int(c['legal']))
        assert c['legal']==d['legal'] and w['ticks']==z['ticks']
    assert len(choices)==len(other) and a['returns']==b['returns']
    return dict(**opening,change=None,leg=None,net=0)


def group(slot,role,files,F,bank,limits,shift):
    from scripts.experimental import tt462_streak_match as match
    folder = job.folder(slot,role)
    plan,meta,geo,log = [folder/name for name in ('protocol.json','fixed.json','geometry.json','choices.json')]
    files.update([meta,geo,plan,log])
    p,r = _read(plan),_read(meta)
    assert p==job.protocol(slot,role) and all(digest(k)==h for k,h in p['pins'].items())
    assert r['protocol']==digest(plan) and len(r['files'])==4
    router = job.Route(role)
    records = _read(log)
    amount = 0.
    games = []
    commands = 0
    for i,sig in enumerate(r['files']):
        src = folder/f'fixed-{i:02}.json.gz'
        assert sig==digest(src)
        g = _read(src)
        assert g['protocol']==r['protocol'] and g['start']==g['end']==p['start'] and g['complete']
        assert digest(folder/f'grip-{i:02}.npz')==g['impulse']['grip']
        assert match.verify_stream(g,p['deck'],i)==r['stats']['scores'][i]
        assert g['impulse']['before']==amount
        updates,choices = [],[]
        router.start()
        for n,(_,point,k,w,c) in enumerate(prev.packets(g)):
            assert c['eligibility']['program']==1 and w['t']==c['onset']
            choices.append(amount)
            router.earned = any(z['legal'] for z in point['credit'][:k])
            assert router.earned==(k>0)
            tick = {name:np.asarray(v) for name,v in w['ticks'][0].items()}
            u = router.motion(F,tick,limits,bank,amount)
            count = len(w['ticks'])
            expected = np.zeros((count,6))
            expected[:min(count,len(u)),:5] = u[:count]
            actual = np.array(point['actions'][w['t']:w['t']+count])
            np.testing.assert_allclose(expected,actual,atol=1.e-10,rtol=0.)
            commands += count
            for end in range(2,count+1):
                router.observe(w['ticks'][end-2:end])
            if w.get('outgoing'):
                first = w['outgoing'][0]
                assert first[0]>=w['t']+count
                observation = prev.sensor.observe(router.arm,shift,w['ticks'],w['t'],[first])
                updates.append([n,first[0],observation])
                if not amount and observation['estimate'] is not None:
                    amount = float(.12*np.sign(observation['estimate']))
        assert choices==g['impulse']['choices'] and updates==g['impulse']['updates']
        assert amount==g['impulse']['after']
        assert router.game[i]==records[i],(i,router.game[i],records[i])
        games.append((g,records[i]))
    return games,_read(geo),r['cpu'],commands


def assess(panels,matched,role):
    current,ref = panels['online'],panels[role]
    gains = sum(a['net']>0 for a in matched[role])
    losses = sum(a['net']<0 for a in matched[role])
    positive = sum(x>y for x,y in zip(current['by_twist'],ref['by_twist'],strict=True))
    passed = (gains-losses>=2 and current['median']>=ref['median'] and current['zeros']<=ref['zeros']
              and current['total']>=ref['total']+(2 if role=='ordinary' else 1)
              and (positive>=2 or role=='frozen'))
    return dict(gained=gains,lost=losses,positive=positive,passed=passed,
                changed=sum(r['change'] is not None for r in matched[role]))


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F
    with np.load(F.BANK) as f,np.load(job.LIMITS) as g,np.load(job.entry.DATA) as v:
        bank,limits,shift = dict(f),g['limits'],v['shift']
    files = {F.BANK,job.LIMITS,job.entry.DATA,Path(__file__),Path(prev.__file__),Path(prev.audit.__file__)}
    games = {k:[] for k in ROLES}
    cpu,commands = 0.,0
    branches = [slot for slot in range(4) if branch(slot)]
    for slot in range(4):
        geometry = []
        for role in ROLES:
            if role=='frozen' and slot not in branches:
                games[role].extend(games['online'][-4:])
                continue
            group_games,geo,time,n = group(slot,role,files,F,bank,limits,shift)
            geometry.append(geo)
            games[role].extend(group_games)
            cpu += time
            commands += n
        assert all(geo==geometry[0] for geo in geometry)
    panels = {k:prev.audit.summarize([g for g,_ in games[k]]) for k in ROLES}
    matched = {k:[compare(u,v) for u,v in zip(games[k],games['online'],strict=True)] for k in ('ordinary','frozen')}
    criteria = {k:assess(panels,matched,k) for k in matched}
    switched = []
    for i,(g,rows) in enumerate(games['online']):
        for c,(_,p,k,w,outcome) in zip(rows,prev.packets(g),strict=True):
            if c['earned']:
                switched.append(dict(index=i,leg=k,paid=outcome['legal'],**c))
    return dict(panels=panels,criteria=criteria,matched=matched,earned=switched,
                branches=branches,cpu=cpu,commands=commands,
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],d['branches'],d['cpu'],d['commands'])
    for k,v in d['panels'].items():
        print(k,{z:x for z,x in v.items() if z not in ('movement','bounce')})
