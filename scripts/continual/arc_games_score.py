"""CL152. Recompute active choices, preparation and refresh on native receipts."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import arc_games as run, prepared_fresh_score as base
from .arc_games import job,ROLE,Deck,arc,digest,_read,_write
from .prepared_fresh_score import pilot,old,check


def audit(p,z,motor,role,F,bank,limits):
    from scripts.experimental import tt1730_approach_history as opt
    choices,leads = [],[]
    n = 0
    for k,w in enumerate(p['windows']):
        t = w['t']
        tick = {key:np.asarray(v) for key,v in w['ticks'][0].items()}
        np.testing.assert_allclose(z[t,9:19],np.r_[tick['q'][:5],tick['ref'][:5]],atol=1.e-10,rtol=0.)
        f = opt.flight(tick['x'])
        selected = bool(k and abs(f[0])<.16 and f[1]>1.29)
        choices.append(selected)
        if selected:
            u = arc.issue(F,opt,bank,w,f,tick['q'][:5],tick['ref'][:5],limits)[0][-1]
        else:
            u = F.gesture(tick,limits,bank,1)
        steps = len(w['ticks'])
        expected = np.zeros((steps,6))
        expected[:min(steps,32),:5] = u[:steps]
        np.testing.assert_allclose(expected,p['actions'][t:t+steps],atol=1.e-10,rtol=0.)
        n += steps
        log = w.get('anticipation',[])
        if not w.get('outgoing'):
            assert not log
            continue
        following = k+1<len(p['windows'])
        end = p['windows'][k+1]['t'] if following else len(p['actions'])
        assert [r[0] for r in log]==list(range(w['outgoing'][0][0],end))
        if following:
            pre = p['windows'][k+1]['pre']
            assert [r[1] for r in log[-len(pre):]]==[r['x'] for r in pre]
        lead = 0
        ready = False
        aim = None
        for h,x,ref,flag in log:
            np.testing.assert_allclose(ref,z[h,14:19],atol=1.e-10,rtol=0.)
            if not ready and x is not None and x[4]<-.85 and x[1]<=.15:
                ready = True
                first = opt.flight(x)
                if abs(first[0])<.16 and first[1]>1.29:
                    q,v,_,_ = arc.target(first)
                    aim = np.clip(q-6*v,*limits[1:,:5])
            assert flag==(aim is not None)
            if flag:
                cmd = np.r_[np.clip((aim-ref)/limits[0,:5],-.8,.8),0.]
                np.testing.assert_allclose(p['actions'][h],cmd,atol=1.e-10,rtol=0.)
                lead += 1
        leads.append(lead)
    return choices,n,leads


def difference(a,b):
    """Give no positive direct credit for a preparation before opponent contact."""
    pair = old.audit.compare(a,b)
    assert pair['before']==pair['after']
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert p['card']==q['card'] and p['shot']==q['shot']
        t = next((j for j,(u,v) in enumerate(zip(p['actions'],q['actions'])) if u!=v),None)
        if t is None:
            assert p['actions']==q['actions'] and p['credit']==q['credit']
            continue
        for k,(x,y) in enumerate(zip(p['windows'],q['windows'])):
            assert x['t']==y['t']
            if max(x['t']+len(x['ticks']),y['t']+len(y['ticks']))<=t:
                assert p['credit'][k]==q['credit'][k]
                continue
            assert k>0
            u,v = [o['placements']['delivered'][k] for o in (p,q)]
            assert u['far_contact']==v['far_contact']
            premature = t<=60*u['far_contact']['time']
            delta = pilot.precision.compare([u['near_bounce']],[v['near_bounce']])
            won = [r['credit'][k]['legal'] for r in (p,q)]
            diff = int(won[1])-int(won[0])
            return dict(pair,point=j,leg=k,change=t,lead=x['t']-t,premature=premature,wins=won,
                      net=min(diff,0) if premature else diff,peak=max(delta.values()),
                      touched=[bool(r.get('near_contact')) for r in (u,v)],depth=-u['near_bounce']['ball'][1])
        raise AssertionError('change outside an incoming movement')
    assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])
    return dict(pair,change=None,net=0)


def report(k):
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    limit = old.base.deck.live_wing.w.m.cap.DATA
    run.PANEL = k
    deck = Deck(k)
    files = {Path(__file__),F.BANK,body.MODEL,limit,old.sensor.entry.DATA,deck.DECK}
    files.update(Path(o.__file__) for o in (run,base,check,run.prior,pilot,job,old,old.audit,
                                           pilot.before,run.prior.trace,run.prior.trace.replay,pilot.precision))
    allocation = _read(deck.DECK)
    deck.validate(allocation['deck'])
    assert all(digest(f)==v for f,v in allocation['pins'].items())
    with np.load(F.BANK) as f,np.load(limit) as l,np.load(old.sensor.entry.DATA) as z:
        bank,limits,shift = dict(f),l['limits'],z['shift']
    games,checks = {},{}
    with run.context(),patch.object(pilot,'audit',audit):
        games['stock'],elapsed,n = pilot.before.game_set('stock',body.Arm(),shift,F,bank,limits,files)
        checks['stock'] = dict(cpu=elapsed,active=n)
        games['prepared'],checks['prepared'] = pilot.group(ROLE,files,run.Motor(),F,bank,limits)
    panels = {key:old.audit.summarize(v) for key,v in games.items()}
    with patch.object(pilot,'first',difference):
        comparison = check.compare(games,panels,'stock')
    a,b = panels['stock'],panels['prepared']
    gain,loss = comparison['gained'],comparison['lost']
    onward = (loss<=1 and gain>=loss and b['zeros']==a['zeros'] and b['median']>=a['median']
              and b['total']>=a['total'])
    missed = lambda v:v['replies'][1]-v['replies'][0]
    comparison['passed'] = gain>loss and b['zeros']<=a['zeros'] and b['median']>=a['median'] and (
                           b['total']>=a['total'] and missed(b)<=missed(a))
    return dict(panels=panels,comparison=comparison,checks=checks,clean=base.clean(games),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},**{'continue':onward})


if __name__=='__main__':
    k = int(sys.argv[1])
    out = report(k)
    _write(Deck(k).root/'results.json',out)
    print(out['continue'],out['checks'],out['clean'])
    for name,v in out['panels'].items():
        print(name,{j:r for j,r in v.items() if j not in ('movement','bounce')})
    print({j:v for j,v in out['comparison'].items() if j!='records'})
