"""Check the composed controller's direct commands and paired native outcomes."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from . import tt788_combined as M
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

C,T,S,P,X,G = M.C,M.T,M.S,M.P,M.X,M.G
R = C.R


def first_change(a,b):
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert p['shot']==q['shot'] and p['card']==q['card']
        if p['actions']==q['actions']:
            assert p['events']==q['events'] and p['placements']==q['placements']
            continue
        t = next(i for i,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
        k = max(i for i,w in enumerate(p['windows']) if w['t']<=t)
        v,w = p['windows'][k],q['windows'][k]
        assert v['t']==w['t'] and v['pre']==w['pre']
        n = t-v['t']+1
        assert n>=7 and v['ticks'][:n]==w['ticks'][:n]
        ca,cb = p['credit'][k],q['credit'][k]
        mode = ca['eligibility'].get('wide')
        if mode is None:
            assert bool(ca['eligibility'].get('slow'))!=bool(cb['eligibility'].get('slow'))
            mode = 'timing'
        else:
            assert n>=11 and mode in ('brake','reach')
        def receipt(pt):
            return T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
        assert receipt(p)==receipt(q)
        return dict(i=a['index'],point=j,leg=k,mode=mode,paid=[ca['legal'],cb['legal']],
                    returns=[a['returns'],b['returns']])
    assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])


def panels(scores):
    return dict(all=R.brief(scores),compact=R.brief(scores[::2]),lateral=R.brief(scores[1::2]))


def audit(p,name,m):
    deck = p['decks'][name]
    mem = C.Memory('carry',p['starts'][name])
    games,changes,scores,files,base = [],[],[],[],[]
    counts = Counter()
    cpu = 0.
    for i in range(24):
        assert deck['assessment'][i]['exposure']==('compact','lateral')[i%2]
        z,g = M.resolve(name,i)
        old = _read(M.baseline(name,i))
        assert z['start']==mem.state() and z['returns']==S.match.verify_stream(g,deck,i)
        mem,trace = C.verify(g,m,mem,live=not z['donor'])
        assert mem.state()==z['end'] and trace==z['trace']
        counts['native'] += int(not z['donor'])
        paid = 0
        for pt in g['points']:
            st = R.W.W.native_stats(pt['events'])
            paid = R.W.W.validate_record(dict(stats=st),pt,paid)['closing']
            for v,o in zip(pt['credit'],rally_outcomes(pt['events']),strict=True):
                tag = v['eligibility'].get('wide','slow' if v['eligibility'].get('slow') else 'ordinary')
                counts[tag] += 1
                counts[tag+'_legal'] += int(o['legal'])
                counts['answers'] += int(o['powered'])
                counts['faults'] += int(not o['legal'])
        assert paid==z['returns']
        delta = first_change(g,old)
        if delta:
            changes.append(delta)
        games.append(g)
        cpu += z['cpu']
        scores.append(paid)
        files.append(_hash(M.path(name,i)))
        base.append(old['returns'])
    assert counts['faults']==24
    net = sum(int(c['paid'][0])-int(c['paid'][1]) for c in changes)
    result = dict(**panels(scores),baseline=panels(base),files=files,changes=changes,net=net,
                  end=mem.n,counts=counts,geometry=R.geo.study(games),cpu=cpu)
    print(name,scores,counts,net,'lateral',result['lateral'],'compact',result['compact'],flush=True)
    return result


def report():
    p = T.check()
    m = M.Motor()
    results = {name:audit(p,name,m) for name in M.ROSTERS}
    def pool(old):
        return R.brief(sum([(z['baseline'] if old else z)['lateral']['scores'] for z in results.values()],[]))
    a,b = pool(False),pool(True)
    rate = sum(z['counts']['answers'] for z in results.values())/sum(z['all']['total'] for z in results.values())
    net = sum(z['net'] for z in results.values())
    ok = R.beats(a,b) and net>=4 and all(z['all']['zeros']<=1 for z in results.values())
    promote = ok and rate>=.99 and all(z['lateral']['median']>z['baseline']['lateral']['median']
              and z['compact']['median']>=z['baseline']['compact']['median'] for z in results.values())
    print(a,b,rate,net,ok,promote)
    _write(M.ROOT/'summary.json',dict(protocol=_hash(M.PLAN),audit=_hash(Path(__file__)),results=results,
        lateral=a,baseline=b,reply_rate=rate,net=net,pooled=ok,promote=promote))


if __name__=='__main__':
    with P.M.context(),P.C.context(),M.context(),X.context(),patch.object(G,'Movement',C.Motion):
        report()
