"""Measure joint effects around a learned equilibrium on different rapid arrivals."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1654_rapid_options as Q
from .tt4_transfer_trial import _read,_write,_hash
C,P,D = Q.C,Q.P,Q.D
E,H = C.E,C.H
ROOT = Path('artifacts/tt1700_paired_effects')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'practice.npz'
SCALE = np.array([.08,.06,.10,.13,.12])


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (C,Q,C.S,C.S.B,H,E,D,P,P.E,E.A,E.A.A,H.T)]
    files.extend([Path(__file__),P.V.C.L.F.CPP,E.PLAN,E.ROOT/'summary.json',H.PLAN])
    for src in (Q,D,H.T,H.T.H,C.S.B):
        files.extend([src.PLAN,src.DATA,src.ROOT/'summary.json'])
        files.extend(Path(r['f']) for r in _read(src.ROOT/'summary.json')['rows'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        scale=SCALE.tolist(),method='With the first six controls fixed, measure ordinary, '
        'TT1630 equilibrium and a positive and negative displacement per joint around '
        'that equilibrium. Compare four TT1631 offsets. Use the first 122 historical '
        'shots for learning effects and 80 later independent arrivals for evaluation. '
        'No approach after +6, referee outcome or alternative supplied to the learner. '
        'Capture all TT1430, TT1540, TT1600, TT1607 and TT1654 follow-ups. Historical '
        'teacher trials only. Compare reach of ten probes to four earlier adjustments.'))


def items(m):
    yield from H.items(m)
    for source in (C.S.B,Q):
        for r,pt,w,c,l in source.load(m,6):
            yield dict(r,panel='1605' if source is C.S.B else '1652'),pt,w,c,l


def cases(m):
    center = _read(E.PLAN)['center']
    hist = _read(E.ROOT/'summary.json')['rows'][:82]
    for r,pt,w,c,latch in items(m):
        row = E.example(r,pt,w,center,False)
        row['panel'] = r['panel']
        goal = E.readout(E.exclude(hist,row),row['early'],row['sign'],center)[3]
        t = w['ticks'][6]
        row.update(goal=goal.tolist(),x=t['x'],q=t['q'],prev=w['ticks'][5]['q'],ref=t['ref'])
        yield row,c,latch,D.tape(pt,w['t']+6)


def score(a,m,sim,row,cut,latch,tape,trims):
    goals = H.options(row['goal'],row['sign'],trims)
    cmds = E.drive(row['ref'],goals,m.limits)
    z = D.score(a,sim,cut,latch,np.concatenate([tape[None],cmds]))
    assert z['legal'][0]==row['paid']
    return {k:z[k] for k in ('approach','exit','landing','legal')}


def stats(y):
    missed = ~y[:,0]
    return dict(n=len(y),paid=y.sum(0).tolist(),losses=int(sum(missed)),
        helped=[int(y[missed,i].any(1).sum()) for i in (slice(1,2),slice(2,12),slice(12,16),slice(1,16))])


def run(slot):
    cfg = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in cfg['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    tr = np.vstack([np.zeros(5),np.diag(SCALE),-np.diag(SCALE),_read(H.PLAN)['trims'][1:5]])
    start = process_time()
    rows,out = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for row,cut,l,tape in cases(m):
            z = score(a,m,sim,row,cut,l,tape,tr)
            rows.append(row)
            out.append(z)
            if len(rows)%40==0:
                print(len(rows),process_time()-start,flush=True)
    assert len(rows)==202
    for k in ('launch','release'):
        assert {r[k] for r in rows[:122]}.isdisjoint(r[k] for r in rows[122:])
    results = {k:np.array([z[k] for z in out]) for k in out[0]}
    np.savez_compressed(DATA,trims=tr,limits=m.limits,**results)
    y = results['legal']
    s = dict(train=stats(y[:122]),test=stats(y[122:]))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,cpu=process_time()-start,
                                     data=_hash(DATA)))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
