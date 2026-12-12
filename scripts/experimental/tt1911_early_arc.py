"""Test earlier preparation on previously unused TT1823 low arrivals."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1910_low_arc as A, tt1823_low_games as F
from .tt4_transfer_trial import _read,_write,_hash

ROOT=Path('artifacts/tt1911_early_arc')
P,D,L=A.P,A.D,A.L
PICKS=[31,98,26,15,102]


def design():
    ROOT.mkdir()
    files=[Path(m.__file__) for m in (A,F,F.partner,P,D,L,L.V)]
    files+=[Path(__file__),F.PLAN,F.ROOT/'prior.json',A.ROOT/'effects.npz',A.ROOT/'summary.json']
    files+=sorted(F.ROOT.glob('prior-??.json.gz'))
    _write(ROOT/'protocol.json',dict(pins={str(i.resolve().relative_to(Path.cwd())):_hash(i) for i in files},
        method='All TT1823 prior earned low shots. Compare activating the same 128 '
        'direct drives at ordinary onset or as soon as the incoming camera y '
        'drops below -.10 in the previous observation history. Group defined by '
        'later onset for diagnostics only. Check original receipts and contacts '
        'from both cut times. Compare coverage for all variants, and separately '
        'for the five chosen on TT1910.',picks=PICKS))


def run():
    p=ROOT/'protocol.json'
    assert all(_hash(Path(f))==h for f,h in _read(p)['pins'].items())
    P.S.C.worker([1])
    a=P.S.M.WORLD[0][0]
    a.max_steps=1000000
    m,sim=P.T.motor('prior'),P.cache._env(a).engine.predict
    coef=A.S.B.H.C.S.R.Arm().coef
    bank=A.programs()
    rows=[]
    with P.T.course(a),F.partner.enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,h in enumerate(_read(F.ROOT/'prior.json')['files']):
            f=F.ROOT/f'prior-{i:02}.json.gz'
            assert _hash(f)==h
            for pt in _read(f)['points']:
                for k,w in enumerate(pt['windows']):
                    t=w['ticks'][0]
                    if not k or L.V.flight(t['x'])[1]>=1.:
                        continue
                    off=next(j-len(w['pre']) for j,tick in enumerate(w['pre']) if tick['x'] and tick['x'][1]<=-.10 and tick['x'][4]<-1.)
                    row=dict(launch=pt['card']['id'],leg=k,offset=off,paid=pt['credit'][k]['legal'])
                    for key,delta in [('onset',0),('early',off)]:
                        u=(w['pre']+w['ticks'])[len(w['pre'])+delta]
                        end=w['t']+delta
                        P.cache._replay(a,pt,0,end,P.R.O.advance)
                        cut=P.cache._Cut.capture(a,D.args(w,m,delta))
                        latch=P.V.table_contact(pt['events'],end)
                        moves=A.arc(u['x'],u['ref'],m.limits,coef,bank)
                        out=D.score(a,sim,cut,latch,np.concatenate([D.tape(pt,end)[None],moves]))
                        assert out['legal'][0]==row['paid']
                        assert bool(out['approach'][0,18])==(pt['placements']['delivered'][k]['near_contact'] is not None)
                        row[key]=dict(legal=(np.flatnonzero(out['legal'][1:])+1).tolist(),
                            flight=L.V.flight(u['x']).tolist(),touches=int(out['approach'][1:,18].sum()))
                    print(row,flush=True)
                    rows.append(row)
    assert len(rows)==6
    _write(ROOT/'summary.json',dict(rows=rows,protocol=_hash(p)))


if __name__=='__main__':
    design()
    run()
