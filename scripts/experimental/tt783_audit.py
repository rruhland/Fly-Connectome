"""Audit both physical native games and each role's sequential learning history."""
from collections import Counter
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import sys
from . import tt783_cross_roster as X
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

A,C,T,P,S = X.A,X.C,X.T,X.P,X.S
R = C.R


def audit(role,n,m,p):
    mem = X.memory(role)
    files,games,records = [],[],[]
    counts,errors = Counter(),[]
    for i in range(n):
        if role=='reset':
            mem = X.memory(role)
        f = X.path(role,i)
        z = _read(f)
        assert z['protocol']==_hash(X.PLAN) and z['role']==role and z['index']==i
        assert z['start']==mem.state() and z['complete']
        g = X.origin(z)
        cold = _read(X.base(i))
        def first(game):
            return next(T.A.receipts.pair_result(pt,0)['incoming'] for pt in game['points'] if pt['credit'])
        assert S.match.verify_stream(g,p['deck'],i)==g['returns']==z['returns']
        assert first(g)==first(cold)
        check,trace = C.verify(g,m,mem)
        assert z['trace']==trace and check.state()==z['end']
        paid,cursor = 0,0
        for j,pt in enumerate(g['points']):
            st = R.W.W.native_stats(pt['events'])
            paid = R.W.W.validate_record(dict(stats=st),pt,paid)['closing']
            for k,(w,o) in enumerate(zip(pt['windows'],rally_outcomes(pt['events']),strict=True)):
                v = trace[cursor]
                assert v['j']==j and v['k']==k and v['digest']==digest_json(mem.state())
                clk = v['clock']
                assert clk and clk['x']==w['ticks'][6]['x']
                x = clk['x']
                pred,use = mem.predict(x)
                assert (pred,use)==(clk['pred'],clk['use'])
                y = next((a for b,d in enumerate(w['ticks']) if (a:=C.H.target(b,d['x'])) is not None),None)
                assert y==clk['target'] and o['reward']==float(v['legal'])
                counts['answers'] += int(o['powered'])
                counts['activated'] += int(use)
                counts['paid'] += int(v['legal'])
                counts['slow_paid'] += int(v['legal'] and use)
                counts['faults'] += int(not v['legal'])
                if y is not None:
                    errors.append(abs(pred-y))
                else:
                    counts['missing'] += 1
                C.H.Clock.update(mem,x,y,v['legal'])
                cursor += 1
        assert paid==z['returns'] and mem.state()==z['end'] and cursor==len(trace)
        files.append(_hash(f))
        games.append(g)
        records.append(z)
    s = R.brief([g['returns'] for g in games])
    assert counts['paid']==s['total'] and counts['faults']==n
    exposure = [c['exposure'] for c in p['deck']['assessment'][:n]]
    s.update(files=files,counts=counts,mae=mean(errors),geometry=R.geo.study(games),
             start=records[0]['start']['n'],end=records[-1]['end']['n'],
             split={k:R.brief([v for v,a in zip(s['scores'],exposure) if a==k]) for k in set(exposure)})
    return s,records


def compare(left,right):
    changes,early = [],[]
    for i,(a,b) in enumerate(zip(left,right,strict=True)):
        delta = A.split(X.origin(a),X.origin(b) if b else _read(X.base(i)))
        if delta:
            changes.append(delta)
        if not b:
            continue
        for v,w in zip(a['trace'][:5],b['trace'][:5]):
            x,y = v['clock'],w['clock']
            if x['x']!=y['x'] or x['target']!=y['target']:
                break
            if x['target'] is not None:
                early.append([abs(t['pred']-t['target']) for t in (x,y)])
            if x['use']!=y['use']:
                break
    return dict(changes=changes,earlier=len(early),early_mae=[mean(vals) for vals in zip(*early)],
                net=sum(int(r['paid'][0])-int(r['paid'][1]) for r in changes),
                longer=sum(r['returns'][0]>r['returns'][1] for r in changes),
                shorter=sum(r['returns'][0]<r['returns'][1] for r in changes))


def retention(record):
    def score(state):
        mem = X.memory('transfer',state)
        errors = []
        for i in range(24):
            z = _read(C.path('carry',i))
            for v in z['trace']:
                clk = v['clock']
                if clk['target'] is not None:
                    errors.append(abs(mem.predict(clk['x'])[0]-clk['target']))
        return mean(errors)
    return [score(record[0]['start']),score(record[-1]['end'])]


def report(n):
    p = T.check()
    m = C.G.L.D.Field()
    z,records = {},{}
    for role in X.ROLES:
        z[role],records[role] = audit(role,n,m,p)
        s = z[role]
        print(role,s['scores'],s['median'],s['total'],s['counts'],flush=True)
    z['frozen'] = R.brief([_read(X.base(i))['returns'] for i in range(n)])
    comparisons = {k:compare(records['transfer'],records.get(k,[None]*n)) for k in z if k!='transfer'}
    a,b = z['transfer'],z['frozen']
    extend = (a['median']>=b['median'] and a['total']>=b['total'] and a['zeros']<=b['zeros']
              and a['counts']['answers']>=.99*a['total'])
    d = comparisons['scratch']
    transfer = R.beats(a,z['scratch']) and d['net']>0 and d['early_mae'][0]<d['early_mae'][1]
    cost = sum(_read(X.path(k,i))['cpu'] for i in range(n)
               for k in (*X.ROLES,'pilot-transfer','pilot-reset','pilot-gated'))
    old = retention(records['transfer'])
    out = dict(protocol=_hash(X.PLAN),results=z,comparisons=comparisons,retention=old,
               extend=extend,transfer=transfer,cpu=cost,audit=_hash(Path(__file__)))
    print('TT754',b,'retention',old,'cache and play',cost,flush=True)
    print('extend',extend,'transfer',transfer,[(k,v['net'],v['longer'],v['shorter']) for k,v in comparisons.items()])
    _write(X.ROOT/('first.json' if n==12 else 'summary.json'),out)


if __name__=='__main__':
    with P.M.context(),P.C.context(),X.context(),patch.object(C.G,'Movement',C.Motion):
        report(int(sys.argv[1]))
