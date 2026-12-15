"""CL107. Check references, actions, departures and first responses in whole games."""
from pathlib import Path
import sys
import numpy as np
from . import live_recovery as job,recovery_trace as trace,live_blade as prev,live_impulse_score as old
from . import central_precision as precision
from .live_recovery import ROOT,_read,_write,digest


def verify_ready(p,z,limits):
    n = 0
    for k,w in enumerate(p['windows']):
        log = w.get('recovery_ref',[])
        if not w.get('outgoing'):
            assert not log
            continue
        start = w['outgoing'][0][0]
        end = p['windows'][k+1]['t'] if k+1<len(p['windows']) else len(p['actions'])
        assert start==w['t']+len(w['ticks'])
        assert [r[0] for r in log]==list(range(start,end))
        for t,ref in log:
            np.testing.assert_allclose(z[t,14:19],ref,atol=1.e-10,rtol=0.)
            expected = np.r_[np.clip((job.GOAL-np.asarray(ref))/limits[0,:5],-.8,.8),0.]
            np.testing.assert_allclose(p['actions'][t],expected,atol=1.e-10,rtol=0.)
            n += 1
    return n


def compare(a,b):
    result = old.audit.compare(a,b)
    assert a['impulse']['choices'][0]==b['impulse']['choices'][0]
    assert result['before']==result['after']
    x,y = [old.audit.live_score.first(g) for g in (a,b)]
    w = y['windows'][0]
    start = w.get('recovery_ref',[[None]])[0][0]
    different = next((i for i,(u,v) in enumerate(zip(x['actions'],y['actions'])) if u!=v),None)
    assert different==start
    result.update(change=start,net=0,depth=None)
    if not result['before']:
        assert not a['returns'] and not b['returns']
        return result
    u,v = [p['windows'][1] for p in (x,y)]
    assert u['t']==v['t'] and u['ticks'][0]['x']==v['ticks'][0]['x']
    assert a['impulse']['choices'][1]==b['impulse']['choices'][1]
    s,t = [p['placements']['delivered'][1] for p in (x,y)]
    assert s['far_contact']==t['far_contact']
    diff = precision.compare([t['near_bounce']],[s['near_bounce']])
    wins = [p['credit'][1]['legal'] for p in (x,y)]
    return dict(result,depth=-s['near_bounce']['ball'][1],onset=u['t'],peak=max(diff.values()),wins=wins,
                hits=[bool(z.get('near_contact')) for z in (s,t)],net=int(wins[1])-int(wins[0]))


def group(slot,arm,shift,F,bank,limits,files):
    from scripts.experimental import tt462_streak_match as match
    root = job.folder(slot)
    plan,meta,geometry = [root/name for name in ('protocol.json','fixed.json','geometry.json')]
    center = root.parent/'prepared.json'
    path = center.with_suffix('.npz')
    files.update([plan,meta,geometry,center,path])
    p,r,g,proof = map(_read,[plan,meta,geometry,center])
    assert p==job.protocol(slot,'carry') and all(digest(k)==h for k,h in p['pins'].items())
    assert r['protocol']==digest(plan) and len(r['files'])==4
    assert proof['source']==digest(meta) and proof['checker']==digest(trace.replay.__file__)
    assert proof['data']==digest(path)
    base = prev.folder(slot,'ordinary')
    assert g==_read(base/'geometry.json') and p['deck']==_read(base/'protocol.json')['deck']
    state,commands,controls = 0.,0,0
    pairs = []
    with np.load(path) as z:
        for i,h in enumerate(r['files']):
            before = trace.cap.source(0,slot,i)
            src = root/f'fixed-{i:02}.json.gz'
            view = root/f'grip-{i:02}.npz'
            files.update([src,before,view])
            assert digest(src)==h
            game = _read(src)
            assert game['protocol']==r['protocol'] and game['start']==game['end']==p['start'] and game['complete']
            assert digest(view)==game['impulse']['grip']
            assert match.verify_stream(game,p['deck'],i)==r['stats']['scores'][i]
            checks = old.replay(arm,shift,'carry',game,state,F,bank,limits)
            state = checks['after']
            commands += checks['commands']
            for j,point in enumerate(game['points']):
                controls += verify_ready(point,z[f'{i}_{j}'],limits)
            pairs.append((_read(before),game))
    return pairs,r['cpu'],proof['cpu'],commands,controls


def assess(panels,matched):
    a,b = panels['ordinary'],panels['prepared']
    positive = sum(x<y for x,y in zip(a['by_twist'],b['by_twist'],strict=True))
    gained,lost = [sum(m['net']==sign for m in matched) for sign in (1,-1)]
    deep_lost = sum(m['net']<0 and m['depth']>=1.1 for m in matched)
    passed = (gained-lost>=2 and b['total']>=a['total']+2 and positive>=2 and not deep_lost and
              b['median']>=a['median'] and b['zeros']<=a['zeros'])
    return dict(gained=gained,lost=lost,deep_lost=deep_lost,positive=positive,passed=passed)


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    goal = precision.ROOT/'results.json'
    np.testing.assert_array_equal(job.GOAL,_read(goal)['goal'])
    files = {goal,prev.ROOT/'results.json',F.BANK,prev.LIMITS,prev.entry.DATA,body.MODEL,Path(__file__)}
    files.update(Path(m.__file__) for m in (job,trace,trace.cap,old,old.audit,prev,body,precision))
    pairs = []
    cpu,replay,commands,controls = 0.,0.,0,0
    with np.load(F.BANK) as f,np.load(prev.LIMITS) as g,np.load(prev.entry.DATA) as v:
        bank,limits,shift = dict(f),g['limits'],v['shift']
    for slot in range(4):
        games,a,b,n,m = group(slot,body.Arm(),shift,F,bank,limits,files)
        pairs.extend(games)
        cpu += a
        replay += b
        commands += n
        controls += m
    panels = {role:old.audit.summarize([pair[i] for pair in pairs]) for i,role in enumerate(('ordinary','prepared'))}
    assert panels['ordinary']['scores']==_read(prev.ROOT/'results.json')['panels']['ordinary']['scores']
    matched = [compare(a,b) for a,b in pairs]
    return dict(panels=panels,matched=matched,criteria=assess(panels,matched),cpu=cpu,replay=replay,
                commands=commands,controls=controls,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],d['cpu'],d['replay'],d['commands'],d['controls'])
    for k,v in d['panels'].items():
        print(k,{key:w for key,w in v.items() if key not in ('movement','bounce')})
