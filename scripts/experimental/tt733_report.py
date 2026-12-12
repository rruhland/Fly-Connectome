"""Rebuild every timed command and compare matched first interventions."""
from pathlib import Path
import sys
import numpy as np
from . import tt733_clock_games as G
from .tt4_transfer_trial import _read,_write,_hash

K,M,T,C,Q = G.K,G.M,G.T,G.C,G.Q


def verify(z,src,model):
    first = None
    total = won = ticks = 0
    assert z['points'][:z['reused']]==src['points'][:z['reused']]
    for j,pt in enumerate(z['points']):
        for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
            assert w['t']==c['onset'] and c['eligibility']==dict(action=1)
            x,q,prev,ref = [np.array(w[a]) for a in ('x','q','prev','ref')]
            n = K.delay(x)
            assert w.get('wait',0)==n
            d = model.read(x,q,prev,ref)[1]
            assert d.tolist()==w['drive']
            if n:
                assert j>=z['reused']
                total += 1
                won += c['legal']
                d = model.read(K.transport(x,n),q,prev,ref)[1]
                assert d.tolist()==w['shifted']
                if first is None:
                    p = src['points'][j]
                    t = w['t']+10
                    before = p['windows'][k]
                    assert p['actions'][:t]==pt['actions'][:t]
                    assert all(before[a]==w[a] for a in ('t','x','q','prev','ref','drive'))
                    def arrival(v):
                        return K.A.receipts.arrival(v['events'],v['placements']['delivered'][k])
                    assert arrival(p)==arrival(pt)
                    first = dict(point=j,leg=k,arrival=arrival(p),delay=n,
                                 old=p['credit'][k]['legal'],new=c['legal'])
            for a,v in enumerate(w['ticks']):
                b = a-n
                assert v['t']==w['t']+10+a<=c['t']
                u = (np.r_[np.clip(d[b]-model.actor.gain@v['s'],-.8,.8),0.] if 0<=b<10 else np.zeros(6))
                assert pt['actions'][v['t']]==u.tolist()
                ticks += 1
    if first is None:
        assert z['returns']==src['returns']
    return dict(first=first,n=total,won=won,ticks=ticks,reused=z['reused'],cpu=z['cpu'])


def report():
    p = T.check()
    baseline = _read(C.ROOT/'summary.json')['results']['drive']
    a = Q.audit.study('drive',p)
    rows = []
    with np.load(M.BANK) as data:
        model = M.Model(data)
    for i,h in enumerate(baseline['files']):
        f = T.path('drive',i)
        v = _read(f)
        source = C.ROOT/f.name
        assert _hash(source)==h==v['source']
        rows.append(verify(v,_read(source),model))
    pairs = Q.audit.compare(a,baseline)
    assert pairs['matched_first']==24
    first = [r['first'] for r in rows if r['first']]
    win = sum(v['new'] and not v['old'] for v in first)
    loss = sum(v['old'] and not v['new'] for v in first)
    out = {k:sum(v[k] for v in rows) for k in ('cpu','reused','n','won','ticks')}
    out.update(affected=len(first),save=win,loss=loss,advance=win-loss>=2 and loss<=1 and
               a['total']>baseline['total'] and a['median']>=baseline['median'] and a['zeros']<=baseline['zeros'])
    print(out,pairs,{k:a[k] for k in ('scores','median','total','zeros','answers','best')})
    _write(G.ROOT/'summary.json',dict(protocol=_hash(G.PLAN),audit=_hash(Path(__file__)),
           source=_hash(C.ROOT/'summary.json'),stats=out,rows=rows,pairs=pairs,result=a))


if __name__=='__main__':
    with M.context(),C.context(),G.context():
        report()
