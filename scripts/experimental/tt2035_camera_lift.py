"""Learn rising stroke examples with a purely optical initialization."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2034_learn_lift as K
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2035_camera_lift')
PLAN = ROOT/'protocol.json'
T,W = K.T,K.W
D,P,C = T.D,T.P,T.C


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(T.__file__),Path(K.__file__),K.PLAN,K.DATA,K.ROOT/'summary.json',
              C.PLAN,C.ROOT/'summary.json',T.ROOT/'summary.json']
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),
        method='Use public TT2034 camera estimate at ordinary onset and TT2032 rising '
        'schedule. Compare optical prior with learned correction. Practice on all 37 '
        'earlier TT2012 gaps with matched innovations. Separately on later 15 TT2032 '
        'gaps, first replay previously selected lob parameters changing only timing '
        'and posture to the public estimate. Then redo 96 teacher trials using '
        'same noise as TT2032. Keep those 15 entirely out of learning for transfer. '
        'These are search results. Only earlier programs can enter a direct player.',
        gate='Credit readout for two additional earlier solutions vs analytic estimate '
        'without fewer later solutions. Seek 8 later solutions with a camera teacher.'))


def samples(m):
    for group in W.GROUPS[:3]:
        yield from list(group.load(m,0))
    yield from T.cases(m)


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    with np.load(K.DATA) as data:
        fit = dict(data)
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows,x,y = C.E.R.previous()
    gaps = {r['i']+W.N:r for r in T.report()['rows']}
    ids = np.r_[np.flatnonzero(~y[:W.N].any(1)),list(gaps)]
    out = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(samples(m)):
            if i not in ids[slot::4]:
                continue
            t = w['ticks'][0]
            assert r['prefix']==rows[i]['prefix']
            rng = np.random.default_rng(20321212+i-W.N if i in gaps else 20351212+i)
            noise = rng.normal(size=(4,24,10))
            verify = np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])
            row = dict(i=i,launch=r['launch'],leg=r['leg'],prefix=r['prefix'])
            for label in ('prior','learned'):
                q,eta = K.predict(t['x'],fit,label=='learned')
                def score(z):
                    u = T.motion(t['ref'],m.limits,q,eta,z)
                    return D.score(a,sim,c,latch,u)
                row[label] = T.practice(score,noise,verify)
                if i in gaps:
                    row[label]['substitute'] = bool(score(gaps[i]['lob']['z'])['legal'][0])
            out.append(row)
            print(i,[k for k in ('prior','learned') if row[k]['paid']],flush=True)
    _write(ROOT/f'part-{slot}.json',dict(plan=_hash(PLAN),rows=out))


def report():
    paths = [ROOT/f'part-{i}.json' for i in range(4)]
    parts = list(map(_read,paths))
    assert all(p['plan']==_hash(PLAN) for p in parts)
    rows = sorted([r for p in parts for r in p['rows']],key=lambda r:r['i'])
    assert len(rows)==len({r['i'] for r in rows})==52
    stats = {}
    for label in ('prior','learned'):
        stats[label] = dict(train=sum(r[label]['paid'] for r in rows[:37]),
            robust=sum(r[label]['paid'] and r[label]['stable']>=12 for r in rows[:37]),
            replay=sum(r[label]['substitute'] for r in rows[37:]),
            later=sum(r[label]['paid'] for r in rows[37:]))
    a,b = stats.values()
    return dict(pins=W.T.G.B.A.pins(paths+[PLAN]),stats=stats,rows=rows,
                passed=b['train']>=a['train']+2 and b['later']>=a['later'])


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['passed'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
