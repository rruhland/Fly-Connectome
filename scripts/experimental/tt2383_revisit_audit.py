"""Verify both wrist tasks and compare adaptation after a table interlude."""
from pathlib import Path
from statistics import mean
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2382_wrist_revisit as R
from .tt4_transfer_trial import _hash,_read,_write

T,V,A,X,G = R.T,R.V,R.A,R.X,R.G
ROOT = Path('artifacts/tt2383_revisit_audit')


def retention(k,j,deck):
    g = _read(X.path(j))
    f = R.path(k,'game')
    saved = _read(f)
    assert saved['key']==k and saved['source']==_hash(X.path(j))
    assert saved['protocol']==_hash(R.PLAN) and saved['returns']==g['returns']>0
    game = {key:g[key] for key in ('index','role','before','end','fit','points','returns')}
    assert saved['digest']==G.panel.digest_json(game)
    assert g['before']==G.panel.digest_json(X.S.start(j)) and g['fit']==_hash(X.cross.FIT)
    X.audit(g,deck)
    change,onset = X.A.scores.compare(g,g,X.S.start(j))
    return dict(key=k,game=j,returns=g['returns'],commands=sum(len(p['actions']) for p in g['points']),
                decisions=len(onset),change=change),G.panel.digest_json(g['end'])


def report():
    p = _read(R.PLAN)
    A.check(p)
    nominal,_ = A.cameras()
    deck = X.S.checked()
    files = [Path(__file__),R.PLAN]
    games,rows = [],[]
    assert [j for _,_,j in R.JOBS]==[j for j in range(G.N) if _read(X.path(j))['returns']]
    for i,(seed,k,j) in enumerate(R.JOBS):
        game,table = retention(k,j,deck)
        games.append(game)
        files.append(R.path(k,'game'))
        first = _read(T.path(k,'table'))
        assert seed!=first['trial']['seed'] and first['final']==_read(files[-1])['state']
        initial = None
        for role in R.ROLES:
            f = R.path(k,role)
            files.append(f)
            d = _read(f)
            assert d['protocol']==_hash(R.PLAN) and d['role']==role and d['table']==table
            assert d['limits']==first['limits']
            if role=='reset':
                assert d['delay']==first['delay']
            a = R.actor(nominal,np.array(d['limits']),first['final'] if role=='carry' else None)
            r = V.verify(d,a,seed,k,p)
            # Carry changes the oscillation frequency used by the same table model.
            b = a.bounce
            rate = np.pi*np.sqrt(d['before']['g']/(2*b.rise))
            assert d['delay']==T.E.T.B.N.M.lag(b.arm.motion,b.inverse[:,2],rate)
            t = d['trial']
            if initial is None:
                initial = t['events'][0]
            assert initial==t['events'][0] and initial!=first['trial']['events'][0]
            heights = [1000*e['rise'] for e in t['events'] if e['kind']=='bounce'][:min(5,r['count'])]
            rows.append(dict(**r,heights=heights))
    stats = {}
    for role in R.ROLES:
        sub = [r for r in rows if r['role']==role]
        ok = all(len(r['heights'])==5 for r in sub)
        stats[role] = dict(thirty=[r['key'] for r in sub if r['count']>=30],
            cap=[r['key'] for r in sub if r['reason'] is None],
            mae=mean(abs(r['rise']-120.) for r in sub),
            five=mean(abs(z-120.) for r in sub for z in r['heights']) if ok else None)
    x,y = stats.values()
    benefit = (all(set(y[k])<=set(x[k]) for k in ('thirty','cap'))
               and x['five'] is not None and y['five'] is not None
               and all(x[k]<=.8*y[k] for k in ('mae','five')))
    return dict(pins=T.L.W.pins(files),games=games,rows=rows,stats=stats,benefit=benefit)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['benefit'])
