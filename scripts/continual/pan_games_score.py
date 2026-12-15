"""CL163. Reconstruct every triggered command and check common-prefix receipts."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import pan_games as run,arc_games_score as previous
from .pan_deck import Deck,_read,_write,digest
from .pan_games import stroke,arc,job,pan
from .arc_games_score import pilot,old,check


def audit(p,z,motor,role,F,bank,limits,rows):
    from scripts.experimental import tt1730_approach_history as opt
    decisions,leads = [],[]
    count = 0
    ready = 0
    for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
        t = w['t']
        tick = {key:np.asarray(v) for key,v in w['ticks'][0].items()}
        ref = tick['ref'][:5]
        np.testing.assert_allclose(z[t,9:19],np.r_[tick['q'][:5],ref],atol=1.e-10,rtol=0.)
        f = opt.flight(tick['x'])
        chosen = int(k>0 and arc.active(f))
        if k and role=='pan' and abs(f[0])>=.16 and motor.player.late.predict(f,None)[1]>.096:
            chosen = 2
        decisions.append(chosen)
        if chosen==2:
            u = stroke.refresh(pan,opt,w,f,limits,'pan',ref)[0]
        elif chosen==1:
            u = arc.issue(F,opt,bank,w,f,tick['q'][:5],ref,limits)[0][-1]
        else:
            u = F.gesture(tick,limits,bank,1)
        n = len(w['ticks'])
        expected = np.zeros((n,6))
        expected[:min(n,32),:5] = u[:n]
        np.testing.assert_allclose(expected,p['actions'][t:t+n],atol=1.e-10,rtol=0.)
        count += n
        r = dict(launch=p['card']['id'],leg=k,prep=ready,stroke=chosen,paid=c['legal'],
                 onset=f.tolist(),premature=False)
        rows.append(r)
        ready = 0
        log = w.get('anticipation',[])
        if not w.get('outgoing'):
            assert not log
            continue
        following = k+1<len(p['windows'])
        end = p['windows'][k+1]['t'] if following else len(p['actions'])
        assert [h[0] for h in log]==list(range(w['outgoing'][0][0],end))
        lead,seen,goal = 0,False,None
        for h,x,ref,flag in log:
            np.testing.assert_allclose(ref,z[h,14:19],atol=1.e-10,rtol=0.)
            if not seen and c['legal'] and h>c['t'] and x is not None and x[4]<-.85 and x[1]<=.15:
                seen = True
                est = opt.flight(job.early.project(x))
                early = opt.flight(x)
                if role=='pan' and abs(est[0])>=.16 and motor.player.early.predict(est,None)[1]>.096:
                    q,v,_ = pan.target(est,'pan',limits)
                    ready = 2
                elif arc.active(early):
                    q,v,_,_ = arc.target(early)
                    ready = 1
                if ready:
                    goal = np.clip(q-6*v,*limits[1:,:5])
                    r['premature'] = not following or h<=60*p['placements']['delivered'][k+1]['far_contact']['time']
            assert (goal is not None)==flag
            if flag:
                cmd = np.r_[np.clip((goal-ref)/limits[0,:5],-.8,.8),0.]
                np.testing.assert_allclose(p['actions'][h],cmd,atol=1.e-10,rtol=0.)
                lead += 1
        leads.append(lead)
    return decisions,count,leads


def breadth(games,flight):
    # The original CL153 trigger audit has been replaced by the independent check above.
    shots = []
    with patch.object(run.credit_cue,'observe',lambda *args:{}):
        for g in games:
            for p in g['points']:
                shots.extend(run.credit_cue.point(p,flight)[1])
    def ranges(key):
        a = np.asarray([s[key] for s in shots])
        return np.percentile(a,[0,50,100],axis=0).tolist() if len(a) else []
    return dict(n=len(shots),fallback=sum(s['choice']>0 for s in shots),
                missing_line=sum(not s['line'] for s in shots),missing_proof=sum(not s['proof'] for s in shots),
                values=ranges('values'),change=ranges('change'),shots=shots)


def report(panel):
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body,tt1730_approach_history as opt
    deck = Deck(panel)
    limit = old.base.deck.live_wing.w.m.cap.DATA
    files = {Path(__file__),F.BANK,body.MODEL,limit,deck.DECK}
    files.update(Path(o.__file__) for o in (run,previous,check,pilot,job,old,old.audit,run.arc_live.prior.trace,
                                           run.arc_live.prior.trace.replay,pilot.precision,opt))
    allocation = _read(deck.DECK)
    deck.validate(allocation['deck'])
    assert all(digest(k)==v for k,v in allocation['pins'].items())
    with np.load(F.BANK) as f,np.load(limit) as l:
        bank,limits = dict(f),l['limits']
    games,checks,shots = {},{},{}
    for role,name in zip(run.ROLES,('stock','prepared')):
        rows = []
        def verify(*args):
            return audit(*args,rows)
        with run.context(panel,role),patch.object(pilot,'audit',verify):
            games[name],checks[name] = pilot.group(role,files,run.Motor(),F,bank,limits)
        checks[name].pop('high')
        checks[name]['decisions'] = rows
        shots[name] = breadth(games[name],opt.flight)
    panels = {k:old.audit.summarize(g) for k,g in games.items()}
    for k,v in panels.items():
        assert v['replies'][0]==shots[k]['n']
    with patch.object(pilot,'first',previous.difference):
        contrast = check.compare(games,panels,'stock')
    a,b = panels['stock'],panels['prepared']
    missed = lambda v:v['replies'][1]-v['replies'][0]
    premature = sum(x['premature'] for r in checks.values() for x in r['decisions'])
    passed = (contrast['gained']>contrast['lost'] and contrast['lost']<=1 and not premature
              and b['median']>=a['median'] and b['total']>=a['total'] and b['zeros']<=a['zeros']
              and missed(b)<=missed(a))
    contrast['passed'] = bool(passed)
    return dict(panels=panels,comparison=contrast,checks=checks,clean=previous.base.clean(games),breadth=shots,
             premature=premature,passed=bool(passed),
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    k = int(sys.argv[1])
    out = report(k)
    _write(Deck(k).root/'results.json',out)
    print(out['passed'],out['premature'],out['clean'])
    for name,v in out['panels'].items():
        print(name,{j:r for j,r in v.items() if j not in ('movement','bounce')})
    print({j:v for j,v in out['comparison'].items() if j!='records'})
