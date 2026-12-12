"""Independent causal, score, assignment and first-change audit for TT775."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from . import tt775_online_clock as C
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

T,G,P,R = C.T,C.G,C.P,C.R


def audit(role,m,deck,n):
    mem = C.Memory(role)
    scores,files,counts = [],[],Counter()
    lag,slow,early = [],[],[]
    games,updates = [],[]
    for i in range(n):
        if role=='reset':
            mem = C.Memory(role)
        path = C.path(role,i)
        z = _read(path)
        assert z['start']==mem.state() and z['index']==i and z['role']==role
        src,game = C.resolve(role,i)
        assert z['complete'] and game['complete'] and game['returns']==z['returns']
        assert C.S.match.verify_stream(game,deck,i)==z['returns']
        if z['donor']:
            assert z['source']==_hash(src) and src==C.source(z['donor'],i)
        prior = _read(C.source('frozen',i))
        def first(g):
            return next(T.A.receipts.pair_result(pt,0)['incoming'] for pt in g['points'] if pt['credit'])
        assert first(game)==first(prior)
        result = C.verify(game,m,mem,live=not z['donor'])
        assert result is not None
        check,trace = result
        assert z['trace']==trace and check.state()==z['end']
        npaid,cursor = 0,0
        for j,pt in enumerate(game['points']):
            st = R.W.W.native_stats(pt['events'])
            npaid = R.W.W.validate_record(dict(stats=st),pt,npaid)['closing']
            for k,(w,o) in enumerate(zip(pt['windows'],rally_outcomes(pt['events']),strict=True)):
                v = trace[cursor]
                assert v['j']==j and v['k']==k and v['digest']==digest_json(mem.state())
                clk = v['clock']
                assert clk is not None and clk['x']==w['ticks'][6]['x']
                x = clk['x']
                pred,use = mem.predict(x)
                assert pred==clk['pred'] and use==clk['use']
                y = next((a for b,d in enumerate(w['ticks']) if (a:=C.H.target(b,d['x'])) is not None),None)
                assert y==clk['target']
                counts['answers'] += int(o['powered'])
                counts['activated'] += int(use)
                counts['paid'] += int(v['legal'])
                counts['slow_paid'] += int(v['legal'] and use)
                counts['faults'] += int(not v['legal'])
                if y is not None:
                    error = abs(pred-y)
                    lag.append(error)
                    if G.L.trigger(x):
                        slow.append(error)
                    if cursor<5:
                        early.append(error)
                else:
                    counts['missing'] += 1
                C.H.Clock.update(mem,x,y,v['legal'])
                cursor += 1
        assert npaid==z['returns'] and mem.state()==z['end'] and cursor==len(trace)
        counts['reused'] += int(bool(z['donor']))
        scores.append(npaid)
        files.append(_hash(path))
        games.append(game)
        updates.append(mem.n.copy())
    s = R.brief(scores)
    assert counts['paid']==s['total'] and counts['faults']==n
    s.update(files=files,counts=counts,clock=[float(np.mean(v)) if v else None for v in (lag,slow,early)],
             updates=updates,cpu=sum(_read(C.path(role,i))['cpu'] for i in range(n)),
             geometry=R.geo.study(games))
    return s


def split(a,b):
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert p['shot']==q['shot'] and p['card']==q['card']
        if p['actions']==q['actions']:
            assert p['events']==q['events'] and p['placements']==q['placements']
            continue
        t = next(i for i,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
        k = max(i for i,w in enumerate(p['windows']) if w['t']<=t)
        v,w = p['windows'][k],q['windows'][k]
        assert v['t']==w['t'] and v['pre']==w['pre'] and v['ticks'][:7]==w['ticks'][:7]
        assert t>=v['t']+6
        ca,cb = p['credit'][k],q['credit'][k]
        act = [bool(c['eligibility'].get('slow')) for c in (ca,cb)]
        assert act[0]!=act[1]
        def receipt(pt):
            return T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
        assert receipt(p)==receipt(q)
        return dict(game=a['index'],point=j,leg=k,tick=t,active=act,paid=[ca['legal'],cb['legal']],
                    returns=[a['returns'],b['returns']])
    assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])


def contrasts(role):
    changes = []
    for i in range(24):
        v = split(C.resolve('carry',i)[1],C.resolve(role,i)[1])
        if v:
            changes.append(v)
    gain = sum(int(a)-int(b) for a,b in (r['paid'] for r in changes))
    return dict(changes=changes,net=gain,wins=sum(r['returns'][0]>r['returns'][1] for r in changes),
                shorter=sum(r['returns'][0]<r['returns'][1] for r in changes))


def report():
    p = T.check()
    model = G.L.D.Field()
    r = {}
    for role in C.ROLES:
        s = r[role] = audit(role,model,p['deck'],24)
        print(role,s['scores'],s['median'],s['total'],s['counts'],s['clock'],s['cpu'],flush=True)
    for role in ('field','frozen'):
        r[role] = R.brief([C.resolve(role,i)[1]['returns'] for i in range(24)])
    d = {role:contrasts(role) for role in ('reset','analytic','positive','field','frozen')}
    print([(k,v['net'],v['wins'],v['shorter']) for k,v in d.items()])
    a = r['carry']
    ok = (all(R.beats(a,r[k]) for k in ('reset','analytic')) and a['zeros']<=1
          and d['reset']['net']>0 and a['counts']['answers']>=.99*a['total'])
    faults = d['positive']['net']>0 and a['total']>r['positive']['total']
    print('online',ok,'mistake',faults,'stronger than fixed',R.beats(a,r['field']))
    _write(C.ROOT/'summary.json',dict(protocol=_hash(C.PLAN),audit=_hash(Path(__file__)),results=r,
        comparisons=d,advance=ok,mistakes=faults,beats_fixed=R.beats(a,r['field'])))


if __name__=='__main__':
    with P.M.context(),P.C.context(),C.context():
        if sys.argv[1:]:
            k,n = sys.argv[1:]
            print(audit(k,G.L.D.Field(),T.check()['deck'],int(n))['scores'])
        else:
            report()
