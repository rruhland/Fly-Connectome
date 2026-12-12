"""Audit whole games, earlier-skill choices and paired outgoing interventions."""
from pathlib import Path
import sys
import numpy as np
from . import tt850_mixed_consensus as X, tt815_actual_workspace as K
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

M,J,C = X.M,X.J,X.J.C
ROOT = Path('artifacts/tt851_transfer_audit')


def pair(a,b):
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert p['shot']==q['shot'] and p['card']==q['card']
        if p['actions']==q['actions']:
            assert p['events']==q['events'] and p['placements']==q['placements']
            continue
        t = next(i for i,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
        k = max(i for i,w in enumerate(p['windows']) if w['t']<=t)
        v,w = p['windows'][k],q['windows'][k]
        h = t-v['t']+1
        assert v['t']==w['t'] and v['pre']==w['pre'] and v['ticks'][:h]==w['ticks'][:h]
        def receipt(pt):
            return J.T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
        assert receipt(p)==receipt(q)
        paid = [r['credit'][k]['legal'] for r in (p,q)]
        width = X.W.L.view(v['ticks'][0]['x'])[1]
        assert abs(width)>.20 or h>=7
        return dict(j=j,k=k,tick=h-1,width=float(width),paid=paid,
                    delta=int(paid[0])-int(paid[1]),arrival=receipt(p))
    assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])


def replay(g,r,start,models):
    assert start==r['start'] and r['score']==g['returns']
    models['reset'] = C.Memory('carry')
    trace = iter(r['trace'])
    score = 0
    attempts,misses = [],[]
    for j,p in enumerate(g['points']):
        assert p['opening_count']==score
        outcomes = C.rally_outcomes(p['events'])
        for k,(w,c,o) in enumerate(zip(p['windows'],p['credit'],outcomes,strict=True)):
            entry = next(trace)
            actual = models['carry']
            assert entry['j']==j and entry['k']==k and entry['digest']==digest_json(actual.state())
            assert o['legal']==entry['legal']==c['legal'] and o['reward']==float(o['legal'])
            score += int(o['legal'])
            if o['legal'] and not o['powered']:
                assert o['won_on_return']
                land = [e for e in p['events'] if e['kind']=='legal_return' and e['side']==1][-1]
                misses.append(dict(j=j,k=k,count=score,xyz=land['location']))
            clk = entry['clock']
            if clk is None:
                continue
            x = w['ticks'][6]['x']
            y = next((v for t,e in enumerate(w['ticks']) if (v:=C.H.target(t,e['x'])) is not None),None)
            assert x==clk['x'] and y==clk['target']
            pred = {key:m.predict(x) for key,m in models.items()}
            assert pred['carry']==(clk['pred'],clk['use'])
            if y is not None:
                attempts.append(dict(legal=o['legal'],pred=pred,y=y))
                for key,m in models.items():
                    if key=='locked' or key=='wins' and not o['legal'] or key=='faults' and o['legal']:
                        continue
                    m.update(dict(clock=clk),o['legal'])
        assert p['closing_count']==score
    assert score==r['score'] and next(trace,None) is None
    assert models['carry'].state()==r['end']
    return attempts,misses


def audit(mixed):
    study = X if mixed else M
    f = study.ROOT/('summary.json' if mixed else 'pilot.json')
    summary,p = _read(f),_read(study.PLAN)
    files = [Path(__file__),Path(K.__file__),Path(C.__file__),Path(study.__file__),f,study.PLAN,K.A.ROUTES,K.A.POSES]
    results,allgames = {},{}
    for role in M.ROLES:
        attempts,misses,games,strikes = [],[],[],[]
        for n,deck in enumerate(p['decks']):
            initial = p['start'] if mixed else p['starts'][n]
            state = initial
            models = {k:C.Memory('carry',None if k in ('cold','wins','faults') else initial)
                      for k in ('cold','carry','wins','faults','locked')}
            for i in (range(X.N) if mixed else M.indices(4)):
                path = study.path(n,i,role)
                files.append(path)
                assert summary['files'][path.name]==_hash(path)
                r = _read(path)
                if mixed:
                    g = r
                    r = dict(r,score=r['returns'])
                elif r['live']:
                    g = r['live']
                else:
                    src = Path(_read(M.W.L.PLAN)['sources'][n][i])
                    files.append(src)
                    assert _hash(src)==r['source']
                    g = _read(src)
                assert J.S.match.verify_stream(g,deck,i)==r['score']
                a,b = replay(g,r,state,models)
                state = r['end']
                attempts.extend(a)
                misses.extend(dict(z,n=n,i=i) for z in b)
                games.append(g)
                strikes.extend((f'{n}-{i}',q,w) for _,q,w in K.strikes(g))
        assert [g['returns'] for g in games]==summary['results'][role]['scores']
        assert len(misses)==summary['results'][role]['total']-summary['results'][role]['replies']
        assert len(strikes)==len(games)+summary['results'][role]['total']
        pred = {k:dict(mae=float(np.mean([abs(z['y']-z['pred'][k][0]) for z in attempts])),
                       differs=sum(z['pred'][k][1]!=z['pred']['carry'][1] for z in attempts))
                for k in models}
        allgames[role] = games
        results[role] = dict(coverage=K.coverage(K.A.calibration(),strikes),misses=misses,
                             predictions=pred,visible=len(attempts))
        print(role,results[role]['coverage']['contacts'],pred)
    changes = [pair(a,b) for a,b in zip(*allgames.values(),strict=True)]
    net = sum(r['delta'] for r in changes if r)
    print(len(changes),sum(bool(r) for r in changes),net)
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/('mixed.json' if mixed else 'lateral.json'),dict(results=results,changes=changes,
        net=net,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))


if __name__=='__main__':
    assert sys.argv[1] in ('mixed','lateral')
    audit(sys.argv[1]=='mixed')
