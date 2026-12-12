"""Post hoc credit audit on shared prefixes. Alternate updates never see future receipts."""
from pathlib import Path
from time import process_time
from . import tt775_audit as A
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

C = A.C


def example(i,k):
    files = [Path(__file__),C.PLAN,Path(A.__file__),Path(C.H.__file__)]
    history = []
    controls = 0
    for j in range(i+1):
        games,traces = [],[]
        for role in ('carry','positive'):
            f = C.path(role,j)
            src,g = C.resolve(role,j)
            files.extend([f,src])
            games.append(g)
            traces.append(_read(f)['trace'])
        p,q = games
        if j<i:
            assert A.split(p,q) is None
            controls += sum(len(pt['actions']) for pt in p['points'])
            assert len(traces[0])==len(traces[1])
            n = len(traces[0])
        else:
            n = k
            assert traces[0][k]['j']==0 and traces[0][k]['k']==k
            if i==18:
                d = A.split(p,q)
                assert (d['point'],d['leg'],d['paid'])==(0,k,[True,False])
                controls += d['tick']
        for v,w in zip(traces[0][:n],traces[1][:n],strict=True):
            assert v['legal']==w['legal']
            assert all(v['clock'][t]==w['clock'][t] for t in ('x','target','use'))
            history.append((j,v['clock']['x'],v['clock']['target'],v['legal']))
    x = traces[0][k]['clock']['x']
    assert x==traces[1][k]['clock']['x']
    def retrain(role,omit=None):
        m = C.H.Clock(role)
        for j,u,y,won in history:
            if won or j!=omit:
                m.update(u,y,won)
        pred,use = m.predict(x)
        if role in ('carry','positive') and omit is None:
            v = traces[int(role=='positive')][k]
            assert v['digest']==digest_json(m.state())
            assert (pred,use)==(v['clock']['pred'],v['clock']['use'])
        return dict(n=m.n,pred=pred,use=use)
    alternatives = {r:retrain(r) for r in ('analytic','negative','positive','uniform','carry')}
    ablate = [retrain('carry',j)['pred'] for j in range(i)]
    f = C.path('reset',i)
    src,reset = C.resolve('reset',i)
    files.extend([f,src])
    delta = A.split(p,reset)
    assert (delta['point'],delta['leg'],delta['paid'])==(0,k,[True,False])
    ref = _read(f)['trace'][k]['clock']
    assert ref['x']==x
    return dict(game=i,leg=k,x=x,matched_controls=controls,history=digest_json(history),
                variants=alternatives,without_each_fault=ablate,reset=ref['pred'],contrast=delta,
                later=traces[0][k]['clock']['target'],
                pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})


if __name__=='__main__':
    start = process_time()
    out = [example(4,0),example(18,5)]
    for r in out:
        print({k:v for k,v in r.items() if k not in ('pins','history','x')})
    _write(C.ROOT/'attribution.json',dict(examples=out,cpu=process_time()-start))
