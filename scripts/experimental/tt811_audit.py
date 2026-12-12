"""Native TT811 accounting including missing decisions and the prior motor."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
from . import tt811_fresh_intercept as J
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

D,M,S,C,T,R = J.D,J.F,J.S,J.C,J.T,J.A.R
exposure,replies = J.A.exposure,J.A.replies


# Adapt TT786 accounting so loss of camera before +10 preserves the arm fault.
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
                if clk is None:
                    assert v['clock'] is None
                    counts['missing'] += 1
                    cursor += 1
                    continue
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


def compare(left,right,prior):
    changes,early = [],[]
    for a,b,g,h in zip(left[0],right[0],left[1],right[1],strict=True):
        delta = D.first(g,h) if prior else M.R.A.split(g,h)
        if delta and prior:
            delta['game'] = delta['i']
        if delta:
            changes.append(delta)
        for v,w in zip(a['trace'][:5],b['trace'][:5]):
            x,y = v['clock'],w['clock']
            if x is None or y is None:
                break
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
    results,data = {},{}
    models = {False:D.Motor(),True:D.M.Motor()}
    for role in roles:
        s,records,games = audit(role,n,p,models[role=='prior'])
        results[role] = s
        data[role] = records,games
        assert s['openings']==results[roles[0]]['openings']
    if roles!=J.ROLES or n!=J.N:
        return
    comparisons = {k:compare(data['carry'],data[k],k=='prior') for k in roles if k not in ('carry','stock')}
    a,b = results['carry'],results['cold']
    assert a['counts']['live']==results['stock']['counts']['live']==n
    accel = R.beats(a['halves'][0],b['halves'][0]) and comparisons['cold']['first_net']>0
    out = dict(protocol=_hash(M.PLAN),audit=_hash(Path(__file__)),results=results,comparisons=comparisons,
               retention=M.R.retention(data['carry'][0]),acceleration=accel,
               panel_pass=a['median']>=30 and a['zeros']<=1,opponent_target=a['replies']['rate']>=.99)
    print(out['panel_pass'],out['opponent_target'],accel,out['retention'])
    _write(M.ROOT/'summary.json',out)


if __name__=='__main__':
    with J.context():
        report((sys.argv[1],),int(sys.argv[2])) if len(sys.argv)>1 else report(J.ROLES,J.N)
