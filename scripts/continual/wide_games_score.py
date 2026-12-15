"""CL140. Recount first changes, later branches and independently replayed tapes."""
from pathlib import Path
import sys
import numpy as np
from . import wide_games as run,opening_score as baseline
from .wide_games import Deck,player,high_trace,ROLES,_read,_write,digest

audit = baseline.old.audit


def pair(a,b):
    start = audit.compare(a,b)
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert p['card']==q['card'] and p['shot']==q['shot']
        if p['actions']==q['actions']:
            assert p['credit']==q['credit'] and p['reason']==q['reason']
            continue
        change = next(i for i,(u,v) in enumerate(zip(p['actions'],q['actions'])) if u!=v)
        for k,(x,y) in enumerate(zip(p['windows'],q['windows'])):
            t = x['t']
            assert t==y['t'] and x['ticks'][0]==y['ticks'][0]
            if t+len(x['ticks'])<=change:
                assert x['ticks']==y['ticks'] and p['credit'][k]==q['credit'][k]
                continue
            assert t<=change<t+len(y['ticks'])
            s,v = (pt['placements']['delivered'][k] for pt in (p,q))
            assert s['far_contact']==v['far_contact']
            won = [pt['credit'][k]['legal'] for pt in (p,q)]
            return dict(start,change=change,point=j,leg=k,card=p['card']['id'],wins=won,
                        net=int(won[1])-int(won[0]))
        raise AssertionError('change outside movement')
    assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])
    return dict(start,change=None,net=0)


def verify(games,F,bank,limits,opt,files,role):
    n = first = 0
    for g in games:
        for pi,p,k,w,c in baseline.old.packets(g):
            tick = {key:np.asarray(v) for key,v in w['ticks'][0].items()}
            x = opt.flight(tick['x'])[0]
            turn = int(np.sign(x)) if abs(x)>.25 else 0
            u = run.guide.roll_scale.motions(F,bank,tick,limits)[3-turn if role=='wide' else 3]
            t = w['t']
            length = min(len(w['ticks']),32)
            np.testing.assert_allclose(np.array(p['actions'][t:t+length])[:,:5],u[:length],atol=1.e-10,rtol=0.)
            if turn:
                n += 1
                first += int(k==0 and p is audit.live_score.first(g))
    replay = 0.
    if role=='wide':
        for i in range(4):
            path = player.folder(i,'stock')
            record = path.parent/'prepared.json'
            data = record.with_suffix('.npz')
            files.update([record,data])
            proof = _read(record)
            assert proof['source']==digest(path/'fixed.json') and proof['data']==digest(data)
            assert proof['checker']==digest(high_trace.replay.__file__)
            assert len(proof['points'])==sum(len(g['points']) for g in games[i*4:i*4+4])
            replay += proof['cpu']
    return dict(eligible=n,openings=first,replay=replay)


def report(k):
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body,tt1730_approach_history as opt
    limit = baseline.old.base.deck.live_wing.w.m.cap.DATA
    deck = Deck(k)
    files = {Path(__file__),F.BANK,body.MODEL,limit,baseline.old.sensor.entry.DATA,deck.DECK}
    files.update(Path(o.__file__) for o in (run,run.guide,run.guide.roll_scale,player,baseline,baseline.old,
                                           audit,high_trace.replay,opt,F,body))
    allocation = _read(deck.DECK)
    deck.validate(allocation['deck'])
    assert all(digest(f)==v for f,v in allocation['pins'].items())
    with np.load(F.BANK) as f,np.load(limit) as l,np.load(baseline.old.sensor.entry.DATA) as z:
        bank,limits,shift = dict(f),l['limits'],z['shift']
    games,checks = {},{}
    for role in ROLES:
        with deck.context(role):
            games[role],cpu,n = baseline.game_set('stock',body.Arm(),shift,F,bank,limits,files)
            checks[role] = dict(cpu=cpu,active=n,**verify(games[role],F,bank,limits,opt,files,role))
    panels = {role:audit.summarize(v) for role,v in games.items()}
    a,b = (panels[r] for r in ROLES)
    pairs = [pair(x,y) for x,y in zip(games['stock'],games['wide'],strict=True)]
    gain,loss = [sum(row['net']==v for row in pairs) for v in (1,-1)]
    openings = sum(not row['before'] and row['after'] for row in pairs)
    lost = sum(row['before'] and not row['after'] for row in pairs)
    assert openings-lost==a['zeros']-b['zeros']
    more = loss<=1 and gain>=loss and openings>=lost and any(r['change'] is not None for r in pairs)
    passed = (openings>=1 and lost==0 and gain>loss and b['total']>=a['total'] and b['median']>=a['median']
              and b['outcomes'].get('opponent_miss',0)<=a['outcomes'].get('opponent_miss',0))
    return dict(panels=panels,records=pairs,checks=checks,openings=[openings,lost],direct=[gain,loss],
                passed=passed,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},
                **{'continue':more})


if __name__=='__main__':
    panel = int(sys.argv[1])
    d = report(panel)
    _write(Deck(panel).root/'results.json',d)
    print(d['checks'],d['openings'],d['direct'],d['passed'],d['continue'])
    for k,p in d['panels'].items():
        print(k,{z:v for z,v in p.items() if z not in ('movement','bounce')})
