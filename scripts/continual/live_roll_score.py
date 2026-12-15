"""CL075. Recount complete matches, reconstruct public strokes and check starts."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from . import live_roll as job, live_score
from .live_roll import ROOT,ROLES,_read,_write,digest


def compare(before,after):
    x,y = live_score.first(before),live_score.first(after)
    assert x['point_index']==y['point_index']
    assert x['card']==y['card'] and x['shot']==y['shot']
    u,v = x['windows'][0],y['windows'][0]
    assert u['t']==v['t'] and u['ticks'][0]==v['ticks'][0]
    assert x['actions'][:u['t']]==y['actions'][:u['t']]
    d,e = [p['placements']['delivered'][0] for p in (x,y)]
    assert d['far_contact']==e['far_contact']
    return dict(launch=x['card']['id'],before=x['credit'][0]['legal'],after=y['credit'][0]['legal'],
                delta=after['returns']-before['returns'])


def group(slot,role,files,bank,limits):
    from scripts.experimental import tt2054_live_policy as F,tt462_streak_match as match
    folder = job.folder(slot,role)
    plan,meta,geo = [folder/name for name in ('protocol.json','fixed.json','geometry.json')]
    files.extend([meta,geo,plan])
    p = _read(plan)
    assert p==job.protocol(slot,role)
    assert all(digest(k)==h for k,h in p['pins'].items())
    h = digest(plan)
    r,geometry = _read(meta),_read(geo)
    amount = job.correction(slot,role)
    assert geometry['offset']==amount and geometry['geometry']['streams']==['left','right']
    assert h==r['protocol'] and len(r['files'])==job.deck.N
    games,commands = [],0
    for i,sig in enumerate(r['files']):
        path = folder/f'fixed-{i:02}.json.gz'
        assert sig==digest(path)
        g = _read(path)
        assert g['protocol']==h and g['start']==g['end']==p['start'] and g['complete']
        assert match.verify_stream(g,p['deck'],i)==r['stats']['scores'][i]
        for pt in g['points']:
            assert len(pt['windows'])==len(pt['credit'])==pt['offers']
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                assert c['eligibility']['program']==1
                tick = {k:np.asarray(v) for k,v in w['ticks'][0].items()}
                motions = job.motion(F,tick,limits,bank,amount)
                n = min(len(w['ticks']),len(motions))
                actual = np.array(pt['actions'][w['t']:w['t']+n])
                np.testing.assert_allclose(motions[:n],actual[:,:5],atol=1.e-10,rtol=0.)
                assert not actual[:,5].any()
                commands += n
        games.append(g)
    return games,geometry,commands,r['cpu']


def summarize(games):
    from scripts.experimental import tt1185_switch_audit as changes,tt2082_depth_audit as depth
    scores = [g['returns'] for g in games]
    points = [p for g in games for p in g['points']]
    earned = [r for p in points for r in depth.receipts(p)]
    outcomes = Counter(p['reason'] for p in points)
    assert outcomes['arm_fault']==len(games)
    assert len(earned)+outcomes['opponent_miss']==sum(scores)
    arrivals = changes.records(games)
    high = [r for r in earned if r['optical_height']>1.04]
    def grade(group):
        return [sum(bool(r['paid']) for r in group),len(group)]
    return dict(scores=scores,total=sum(scores),by_twist=np.reshape(scores,(4,-1)).sum(1).tolist(),
                median=float(np.median(scores)),zeros=scores.count(0),outcomes=dict(outcomes),
                failures=dict(Counter(p['terminal']['reason'] for p in points if p['reason']=='arm_fault')),
                high=grade(high),low=grade([r for r in earned if r['optical_height']<=1.04]),
                families=dict(Counter(r['family'] for r in earned)),
                fallback=dict(Counter(r['family'] for r in earned if not r['proof'] and r['family']!='regular')),
                replies=[len(earned),sum(scores)],movement=changes.summarize(arrivals),
                bounce=depth.J.A.A.G.stats(earned) if earned else None)


def assess(groups):
    new = groups['after_miss']
    def test(k):
        old = groups[k]
        positive = sum(x>y for x,y in zip(new['by_twist'],old['by_twist'],strict=True))
        return bool(new['total']>=old['total']+(4 if k=='stay' else 3) and new['median']>=old['median']
                    and new['zeros']<=old['zeros']-int(k=='stay') and positive>=3)
    return dict(transfer=test('stay'),precision=test('sign'))


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F
    limits_file = job.deck.live_wing.w.m.cap.DATA
    files = [Path(__file__),F.BANK,limits_file]
    with np.load(F.BANK) as f,np.load(limits_file) as g:
        bank,limits = dict(f),g['limits']
    games = {r:[] for r in ROLES}
    commands,cpu = 0,0.
    for slot in range(4):
        geometry = []
        for role in ROLES:
            group_games,geo,n,time = group(slot,role,files,bank,limits)
            games[role].extend(group_games)
            commands += n
            cpu += time
            geometry.append((geo['geometry'],geo['settings']))
        assert geometry[0]==geometry[1]==geometry[2]
    panels = {r:summarize(games[r]) for r in ROLES}
    matched = {r:[compare(u,v) for u,v in zip(games[r],games['after_miss'],strict=True)]
               for r in ('stay','sign')}
    return dict(panels=panels,criteria=assess(panels),matched=matched,commands=commands,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['criteria'],out['commands'],out['cpu'])
    for k,v in out['panels'].items():
        print(k,{key:w for key,w in v.items() if key not in ('movement','bounce')})
