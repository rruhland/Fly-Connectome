"""Test the coupled rim response in uninterrupted play with actual timing updates."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt805_native_intercept as N, tt788_audit as A
from .tt4_transfer_trial import _read,_write,_hash

M,C,E,P,G,X,T = N.M,N.C,N.E,A.P,A.G,A.X,A.T
ROOT = Path('artifacts/tt806_intercept_games')
PLAN = ROOT/'protocol.json'
NAMES = E.PANELS


class Motor(M.Motor):
    def readout(self,memory,x,q,prev,ref,d):
        d,e = super().readout(memory,x,q,prev,ref,d)
        if isinstance(memory,C.Memory):
            change = N.response(self,x,q,prev,ref,d)
            if change is not None:
                u,note = change
                return d+u,dict(e,intercept=note)
        return d,e


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = N.ROOT/'summary.json'
    assert _read(src)['advance']
    files = [Path(v.__file__) for v in (N,N.K,N.R,E,M,A,P,C,G,X,T,M.W,C.H)]
    files += [Path(__file__),src,N.PLAN,M.PLAN,E.D.PLAN,E.PLAN,M.ROOT/'summary.json',
              E.D.ROOT/'summary.json',P.H.MODEL,G.L.D.BANK]
    decks,starts,origins = {},{},{}
    for name in NAMES:
        f,k = (E.D.PLAN,'combined') if name=='TT786' else (M.PLAN,name)
        decks[name] = _read(f)['decks'][k]
        starts[name] = _read(f)['starts'][k]
        paths = [N.source(name,i) for i in range(24)]
        files.extend(paths)
        origins[name] = list(map(str,paths))
    _write(PLAN,dict(decks=decks,starts=starts,origins=origins,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT788 and TT792 combined, exact starts and carried timing memory '
        'as originally assigned for each 24-game block. Apply TT805 on all ordinary '
        'offers including beyond 30. Use TT788 caching with complete motion and timing '
        'audit. Replay from launch after divergence, including physical opponent and '
        'further serves. The fixed intervention was informed by all three panels. '
        'No fresh or learned motor claim.',
        gate='Seek >=4 net first saves, >=99% pooled replies, <=1 immediate per panel, '
        'higher pooled median and more games reaching 30 with improved median on at '
        'least two panels. Also require nondecreasing pooled lateral median. Inspect '
        'both assignment types and total returns. Keep earlier comparator.'))


def first(a,b):
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert p['shot']==q['shot'] and p['card']==q['card']
        if p['actions']==q['actions']:
            assert p['events']==q['events'] and p['placements']==q['placements']
            continue
        t = next(i for i,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
        k = max(i for i,w in enumerate(p['windows']) if w['t']<=t)
        v,w = p['windows'][k],q['windows'][k]
        n = t-v['t']+1
        assert n>=7 and v['t']==w['t'] and v['pre']==w['pre'] and v['ticks'][:n]==w['ticks'][:n]
        ca,cb = p['credit'][k],q['credit'][k]
        mode = ca['eligibility'].get('intercept')
        if mode is None:
            assert bool(ca['eligibility'].get('slow'))!=bool(cb['eligibility'].get('slow'))
        else:
            assert n>=11
        def receipt(pt):
            return T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
        assert receipt(p)==receipt(q)
        return dict(i=a['index'],point=j,leg=k,mode=mode or 'timing',paid=[ca['legal'],cb['legal']],
                    returns=[a['returns'],b['returns']])
    assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])


def context():
    orig = _read(PLAN)['origins']
    return patch.multiple(M,PLAN=PLAN,ROOT=ROOT,ROSTERS=NAMES,Motor=Motor,
                          baseline=lambda name,i:Path(orig[name][i]))


def report():
    p = T.check()
    with patch.object(A,'first_change',first):
        results = {k:A.audit(p,k,Motor()) for k in NAMES}
    def pooled(base):
        return A.panels(sum([(v['baseline'] if base else v)['all']['scores'] for v in results.values()],[]))
    a,b = pooled(False),pooled(True)
    net = sum(v['net'] for v in results.values())
    replies = sum(v['counts']['answers'] for v in results.values())/a['all']['total']
    advance = (net>=4 and replies>=.99 and max(v['all']['zeros'] for v in results.values())<=1
               and a['all']['median']>b['all']['median'] and a['all']['ge30']>b['all']['ge30']
               and a['lateral']['median']>=b['lateral']['median']
               and sum(v['all']['median']>v['baseline']['all']['median'] for v in results.values())>=2)
    print(net,replies,a['all']['median'],b['all']['median'],advance)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results,pooled=a,baseline=b,
         net=net,reply_rate=replies,advance=advance))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with P.M.context(),P.C.context(),context(),M.context(),X.context(),patch.object(G,'Movement',C.Motion):
            if cmd=='report':
                report()
            else:
                M.run(cmd,NAMES.index(cmd))
