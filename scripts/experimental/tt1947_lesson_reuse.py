"""Do the newly verified solutions transfer to other launches at equal cost?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1946_native_timing as W
from .tt4_transfer_trial import _hash,_read,_write

T,H,P = W.T,W.T.H,W.P
ROOT = Path('artifacts/tt1947_lesson_reuse')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'transfer.npz'


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (T,W,H,H.C,H.C.Z,H.A,H.B,H.B.H.C.A)]
    paths += [Path(__file__),W.ROOT/'summary.json',T.PLAN,T.C.DATA,T.C.ROOT/'summary.json',
              H.B.DATA,H.B.ROOT/'summary.json',H.B.H.DATA,H.B.H.ROOT/'summary.json']
    for m in (H.C,H.C.Z):
        paths.extend([m.PLAN,m.DATA,m.ROOT/'summary.json'])
    _write(PLAN,dict(pins=T.G.B.A.pins(paths),
        method='Compare the five TT1550 lessons to that bank enlarged by all '
        'eight verified warm-onset TT1945 successes, on every disjoint earned '
        'TT1703 and TT1745 prior arrival. Nearest TT1453 distance first, cap '
        'at five attempts, ties older first. Teacher only. Compare first '
        'attempt, five attempts, all, and five cold draws. Never add held '
        'lessons. Disclose duplicates. Test cross-launch recoveries and cost '
        'to existing wins separately. Archived panels previously studied.',
        gate='Require two more prior failures solved within five, no decrease '
        'in first-attempt totals, and more fault coverage than cold within five.'))


def stats(y,k):
    n = np.arange(len(y))
    def counts(v):
        return dict(total=int(v.sum()),saved=int((v&~y[:,0]).sum()),lost=int((~v&y[:,0]).sum()))
    return dict(one=counts(y[n,k[:,0]]),five=counts(y[n[:,None],k[:,:5]].any(1)),
                all=counts(y[n[:,None],k].any(1)))


def report(y,order):
    s = {k:stats(y,a) for k,a in order.items()}
    a,b,c = [s[k] for k in ('old','expanded','cold')]
    ok = (b['five']['saved']>=a['five']['saved']+2 and b['one']['total']>=a['one']['total']
          and b['five']['saved']>c['five']['saved'])
    return dict(stats=s,advance=ok)


def run(slot):
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coef = H.B.H.C.S.R.Arm().coef
    center = np.pi/2-np.arctan2(*coef[-2:,1][::-1])
    old = H.bank(m)
    lessons = {r['prefix']:r['warm']['chosen'] for r in W.lessons() if r['warm']['paid']}
    extra = [dict(launch=r['launch'],release=H.A.A.finger(pt['shot']),chosen=lessons[r['prefix']],
                  **{k:w['ticks'][0][k] for k in ('x','q')})
             for r,pt,w,c,l in T.C.load(m,0) if r['prefix'] in lessons]
    bank = old+extra
    assert len(old)==5 and len(extra)==8
    z = np.array([v['chosen'] for v in bank])
    features = np.array([H.B.H.C.A.key(v,center) for v in bank])
    rows,awards,idx = [],[],[]
    rng = np.random.default_rng(19471212)
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for panel,source in [(1703,H.C.Z),(1745,H.C)]:
            for r,pt,w,c,l in source.load(m,0):
                release = H.A.A.finger(pt['shot'])
                assert all(v['launch']!=r['launch'] and v['release']!=release for v in bank)
                t = w['ticks'][0]
                dist = np.linalg.norm(features-H.B.H.C.A.key(t,center),axis=1)
                k = np.argsort(dist,kind='stable')+1
                idx.append(dict(old=k[k<=5],expanded=k,cold=np.arange(14,19)))
                cold = np.vstack((np.zeros(10),rng.normal(size=(4,10))))
                moves = H.B.motion(t['x'],t['ref'],m.limits,coef,np.vstack((z,cold)))
                u = np.concatenate([H.D.tape(pt,w['t'])[None],moves])
                result = H.D.score(a,sim,c,l,u)
                y = result['legal']
                assert y[0]==r['paid'] and bool(result['approach'][0,18])==r['touched']
                rows.append(dict(panel=panel,prefix=r['prefix'],launch=r['launch'],leg=r['leg'],release=release))
                awards.append(y)
    assert len(rows)==55
    order = {k:np.stack([r[k] for r in idx]) for k in idx[0]}
    y = np.stack(awards).astype(bool)
    np.savez_compressed(DATA,y=y,z=z,**order)
    s = report(y,order)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),data=_hash(DATA),rows=rows,
             sources=[dict(launch=r['launch'],release=r['release']) for r in bank],
             unique=len(np.unique(z,axis=0)),**s))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
