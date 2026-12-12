"""Incrementally append coached right movements to existing local regressions."""
from pathlib import Path
from time import process_time
from copy import copy
import sys
import numpy as np
from . import tt895_right_rehearsal as B, tt779_rescue_phase as D
from .tt4_transfer_trial import _read,_write,_hash

H,C,V = B.H,B.C,B.R.V
U,T,J,W = V.U,V.T,V.J,B.W
ROOT = Path('artifacts/tt896_right_insertion')
PLAN = ROOT/'protocol.json'
ROLES = ('base','repairs','preserved','all','permuted')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (B,H,C,V,V.A,V.A.R,T,T.Q,J,W,D,D.T.P,U.R,H.R.T.X.M)]
    files += [Path(__file__),B.PLAN,B.ROOT/'summary.json',H.PLAN,H.ROOT/'summary.json',
              C.PLAN,C.ROOT/'summary.json',T.BANK,U.E.F.CPP]
    files.extend(B.source(i) for i in range(12))
    files.extend(C.path(i) for i in range(16))
    _write(PLAN,dict(roles=ROLES,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Test a different representation of the 14 new TT893 right '
        'successes. Keep TT848 local affine extrapolation and late adjustments. '
        'Insert one real training point per movement into all three original '
        'regressions, no reflection or upweighting of new data. Contrast '
        'coached repairs, coached versions of existing wins, all, and rotating '
        'all drive labels by one. Nominal TT670 fixed optics and propagated '
        'encoders on every TT894 ordinary right cue. TT895 grades known. '
        'No teacher or future sensor data in the learned readout.',
        gate='Require >=85% fidelity, >=3 real fault rescues, <=1 lost '
        'win, >=3 net and beating permuted. Require beating both subsets '
        'for evidence that both types contribute. No bandwidth search.'))


def lessons(m):
    for i in range(16):
        z = _read(C.path(i))
        if not z['replay']['legal']:
            continue
        h = z['history']
        d = D.T.P.encode(h[13:34],z['tape'][:20],m.actor.gain)
        yield np.array([v['x'] for v in h[14:25]]),d,z['case']['paid']


def append(prior,x,y):
    return J.Prior(np.vstack([prior.x,x]),np.vstack([prior.y,y]))


def extend(m,l,rotate=False):
    p = copy(m.policy)
    p.old = copy(p.old)
    p.old.policy = []
    p.models = []
    x,d,_ = zip(*l)
    d = np.stack(d)
    if rotate:
        d = np.roll(d,1,axis=0)
    y = T.Q.code(d)
    labels = np.c_[y,d.reshape(len(d),100)]
    for j,v in enumerate(np.stack(x).transpose(1,0,2)):
        key = np.stack([T.L.key(a) for a in v])
        proj = np.stack([W.key(a) for a in v])
        a,b,c = m.policy.models[j]
        p.old.policy.append(append(m.policy.old.policy[j],key,labels))
        p.models.append((a,append(b,proj,y),append(c,proj,y)))
    n = copy(m)
    n.policy = p
    return n


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    now = process_time()
    m = H.R.T.X.M.Motor()
    l = list(lessons(m))
    models = [m,extend(m,[r for r in l if not r[2]]),extend(m,[r for r in l if r[2]]),
              extend(m,l),extend(m,l,True)]
    U.E.F.compiled()
    U.init()
    rows,skipped = [],[]
    for r in _read(B.ROOT/'summary.json')['rows']:
        pt = _read(B.source(r['parent']))['point']
        k = r['leg']
        w = pt['windows'][k]
        e = pt['credit'][k]['eligibility']
        if not e or e.get('slow'):
            skipped.append([r['parent'],k])
            continue
        h = w['pre']+w['ticks'][:11]
        grades = [V.A.grade(m,h,D.drive(n,h)) for n in models]
        rows.append(dict(i=r['parent'],k=k,lateral=True,first=not k,paid=r['paid'],grades=grades))
    s = V.A.R.stats(rows)
    ok = [name for i,name in enumerate(ROLES[1:4],1) if s['agree']>=.85*s['n']
          and s['lateral'][i]>=3 and s['lost'][i]<=1 and s['legal'][i]>=s['legal'][0]+3
          and s['legal'][i]>s['legal'][-1]]
    print(s,skipped,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,skipped=skipped,stats=s,
        advance=ok,both='all' in ok and s['legal'][3]>max(s['legal'][1:3]),cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
