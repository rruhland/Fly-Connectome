"""Recompute TT786 credit, pre-update predictions, memory and fair paired contrasts."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from . import tt786_fresh_clock as M
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

C,T,S,R = M.C,M.T,M.S,M.R.R


def exposure(games):
    cuts = dict(x=[-.3,-.15,0,.15,.3],z=[.9,.95,1.,1.05],speed=[3.,3.5,4.,4.5])
    rows = []
    for g in games:
        for pt in g['points']:
            for d in pt['placements']['delivered']:
                if not d['near_bounce']:
                    continue
                line = d['receive_line']
                if line:
                    rows.append(dict(x=line['xyz'][0],z=line['xyz'][2],
                        speed=float(np.linalg.norm(line['velocity'])),paid=d['near_landed']))
    def bins(k,edges):
        def count(records):
            return np.histogram([r[k] for r in records],[-np.inf,*edges,np.inf])[0].tolist()
        return dict(edges=edges,offers=count(rows),legal=count(r for r in rows if r['paid']))
    return dict(lines=len(rows),unique=len(set((r['x'],r['z'],r['speed']) for r in rows)),
                bins={k:bins(k,e) for k,e in cuts.items()})


def replies(scores,answers):
    # Resample streaks as units, preserving the within-streak clustering.
    a,b = np.asarray(scores),np.asarray(answers)
    assert np.all((0<=b)&(b<=a))
    idx = np.random.default_rng(M.SEED).integers(len(a),size=(20000,len(a)))
    n,t = a[idx].sum(axis=1),b[idx].sum(axis=1)
    return dict(answers=answers,rate=sum(answers)/sum(scores) if sum(scores) else None,
        bootstrap95=np.quantile(t[n>0]/n[n>0],[.025,.975]).tolist() if n.any() else None)


def audit(role,n,p,m):
    mem = M.memory(role,p)
    files,records,games,openings,errors,answers = [],[],[],[],[],[]
    counts = Counter()
    longest = 0
    for i in range(n):
        if role=='reset':
            mem = M.memory(role,p)
        f = M.path(role,i)
        z = _read(f)
        src,g = M.resolve(role,i)
        assert z['start']==mem.state() and S.match.verify_stream(g,p['deck'],i)==z['returns']
        assert not g['donor'] and g['protocol']==_hash(M.PLAN)
        assert g['role']==(z['donor'] or role) and src==M.path(g['role'],i)
        assert g['points'][-1]['reason']=='arm_fault'
        if role!='stock':
            check,trace = C.verify(g,m,mem,live=not z['donor'])
            assert z['trace']==trace and check.state()==z['end']
        else:
            assert not z['trace']
        paid,cursor,answered = 0,0,0
        opening = None
        for j,pt in enumerate(g['points']):
            assert pt['reason']!='timeout'
            st = R.W.W.native_stats(pt['events'])
            paid = R.W.W.validate_record(dict(stats=st),pt,paid)['closing']
            longest = max(longest,st['near'])
            offers = rally_outcomes(pt['events'])
            assert sum(o['powered'] for o in offers)==st['answered']
            answered += st['answered']
            if opening is None and offers:
                opening = T.A.receipts.pair_result(pt,0)['incoming']
            for k,o in enumerate(offers):
                assert o['reward']==float(o['legal'])
                counts['paid'] += int(o['legal'])
                counts['faults'] += int(not o['legal'])
                if role=='stock':
                    continue
                w,v = pt['windows'][k],trace[cursor]
                assert (v['j'],v['k'],v['legal'],v['digest'])==(j,k,o['legal'],digest_json(mem.state()))
                clk = v['clock']
                assert clk['x']==w['ticks'][6]['x']
                pred,use = mem.predict(clk['x'])
                assert (pred,use)==(clk['pred'],clk['use'])
                y = next((a for b,d in enumerate(w['ticks']) if (a:=C.H.target(b,d['x'])) is not None),None)
                assert y==clk['target']
                if y is not None:
                    errors.append(abs(pred-y))
                else:
                    counts['missing'] += 1
                counts['activated'] += int(use)
                counts['slow_paid'] += int(use and o['legal'])
                if role!='locked':
                    C.H.Clock.update(mem,clk['x'],y,o['legal'])
                cursor += 1
        assert opening and paid==z['returns'] and mem.state()==z['end'] and cursor==len(z['trace'])
        counts['answers'] += answered
        counts['live'] += int(not z['donor'])
        counts['points'] += len(g['points'])
        answers.append(answered)
        openings.append(opening)
        files.append(_hash(f))
        records.append(z)
        games.append(g)
    scores = [g['returns'] for g in games]
    s = R.brief(scores)
    assert counts['paid']==s['total'] and counts['faults']==n
    labels = [c['exposure'] for c in p['deck']['assessment'][:n]]
    s.update(files=files,counts=counts,mae=mean(errors) if errors else None,geometry=R.geo.study(games),
             coverage=exposure(games),longest_point=longest,openings=openings,replies=replies(scores,answers),
             start=records[0]['start']['n'],end=records[-1]['end']['n'],cpu=sum(z['cpu'] for z in records),
             split={k:R.brief([v for v,a in zip(scores,labels) if a==k]) for k in sorted(set(labels))},
             halves=[R.brief(scores[k:k+12]) for k in range(0,n,12)])
    print(role,scores,s['median'],s['total'],counts,flush=True)
    return s,records,games


def compare(left,right):
    changes,early = [],[]
    for a,b,g,h in zip(left[0],right[0],left[1],right[1],strict=True):
        delta = M.R.A.split(g,h)
        if delta:
            changes.append(delta)
        for v,w in zip(a['trace'][:5],b['trace'][:5]):
            x,y = v['clock'],w['clock']
            if x['x']!=y['x'] or x['target']!=y['target']:
                break
            if x['target'] is not None:
                early.append([abs(t['pred']-t['target']) for t in (x,y)])
            if x['use']!=y['use']:
                break
    def net(rows):
        return sum(int(r['paid'][0])-int(r['paid'][1]) for r in rows)
    return dict(changes=changes,earlier=len(early),early_mae=[mean(vals) for vals in zip(*early)],
                net=net(changes),first_net=net(r for r in changes if r['game']<12),
                longer=sum(r['returns'][0]>r['returns'][1] for r in changes),
                shorter=sum(r['returns'][0]<r['returns'][1] for r in changes))


def report(roles,n):
    p = T.check()
    m = M.G.L.D.Field()
    results,data = {},{}
    for role in roles:
        s,records,games = audit(role,n,p,m)
        results[role] = s
        data[role] = records,games
        assert s['openings']==results[roles[0]]['openings']
    if roles!=M.ROLES or n!=M.N:
        return
    comparisons = {k:compare(data['carry'],data[k]) for k in roles[1:-1]}
    a,b = results['carry'],results['cold']
    assert a['counts']['live']==results['stock']['counts']['live']==n
    accel = R.beats(a['halves'][0],b['halves'][0]) and comparisons['cold']['first_net']>0
    out = dict(protocol=_hash(M.PLAN),audit=_hash(Path(__file__)),results=results,comparisons=comparisons,
               retention=M.R.retention(data['carry'][0]),acceleration=accel,
               panel_pass=a['median']>=30 and a['zeros']<=1,opponent_target=a['replies']['rate']>=.99)
    print(out['panel_pass'],out['opponent_target'],accel,out['retention'])
    _write(M.ROOT/'summary.json',out)


if __name__=='__main__':
    with M.context():
        report((sys.argv[1],),int(sys.argv[2])) if len(sys.argv)>1 else report(M.ROLES,M.N)
