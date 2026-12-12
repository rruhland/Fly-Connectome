"""How much does the student's local regression shrink the reconstructed ball crossing?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt833_translated_stroke as P
from .tt4_transfer_trial import _read,_write,_hash

L,T,D = P.L,P.T,P.D
ROOT = Path('artifacts/tt838_affine_bias')
PLAN = ROOT/'protocol.json'
CUT = .030


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (P,L,T,T.Q,T.L,P.P.J,D,L.V.W)]
    files += [Path(__file__),L.PLAN,T.BANK]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='At +6 and +10 inspect the actual linear weights over 80 local '
        'examples in the TT742 readout. Combine the donors projected X and Z '
        'using the same signed weights and compare with the actual public '
        'projection at this instant. Measure how much target displacement '
        'regularization leaves unsupported. Hold prior choices fixed. '
        'TT806 and TT811 ordinary historical attempts. Awards, previous low '
        'warnings and lateral failures seen. Run alongside TT837.',
        gate='For the earlier tick test a new movement if >=10 actual first-30 '
        'losses across at least three panels among no more than 180 flags at '
        '30 mm unsupported displacement and at least 5 lateral. Require '
        'positive signed agreement between unsupported displacement and forecast '
        'tangential offset at +10 on >=60% flagged errors. If earlier fails, '
        'assess later against the same criteria. Do not tune cutoff.'))


def donors(j):
    with np.load(T.BANK) as f:
        x = f['x'][:,j]*[.16,.31,.12,.88,.7,1.35]+[0,-1,.95,0,-3.7,0]
    return np.stack([L.view(v)[1:3] for v in x])


def weights(model,key):
    d,idx = model.tree.query(key,k=80)
    x = np.c_[np.ones(len(idx)),model.x[idx]-key]
    w = np.maximum(d,.12)**-2
    w /= w.sum()
    a = x.T*w
    hat = np.linalg.solve(a@x+np.diag([0.]+[.025]*6),a)[0]
    return idx,w,hat


def bias(model,points,x):
    k = T.L.key(x)
    idx,_,hat = weights(model,k)
    return L.view(x)[1:3]-hat@points[idx]


def items():
    m = D.Motor()
    proj = {j:donors(j) for j in (6,10)}
    for n,group in enumerate(_read(L.PLAN)['sources']):
        for i,f in enumerate(group):
            for j,p in enumerate(_read(Path(f))['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    e = c['eligibility']
                    if not e or e.get('slow') or p['opening_count']+k>=30:
                        continue
                    ticks = w['ticks']
                    if any(L.view(ticks[b]['x']) is None for b in proj):
                        continue
                    shift = np.stack([bias(m.policy.policy[b],proj[b],ticks[b]['x']) for b in proj])
                    radius = np.linalg.norm(shift,axis=1)
                    off = None
                    if max(radius)>=CUT:
                        a,b = ticks[9:11]
                        x = b['x']
                        body = b['q'],a['q'],b['ref']
                        d,note = m.readout(D.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
                        assert note=={k:v for k,v in e.items() if k!='clock'}
                        off = D.N.W.feature(m,x,*body,d)[2][[0,2]].tolist()
                    yield dict(n=n,i=i,j=j,k=k,first=k+p['opening_count']==0,lateral=p['card']['exposure']=='lateral',
                        paid=c['legal'],shift=shift.tolist(),radius=radius.tolist(),off=off)


def stats(rows,j):
    sub = [v for v in rows if v['radius'][j]>=CUT]
    err = [v for v in sub if not v['paid']]
    same = sum(float(np.dot(v['shift'][j],v['off']))>0 for v in err)
    panels = len(set(v['n'] for v in err))
    side = sum(v['lateral'] for v in err)
    return dict(n=len(sub),fail=len(err),lat=side,first=sum(v['first'] for v in err),
        same=same,panels=panels,advance=len(sub)<=180 and len(err)>=10 and panels>=3
        and side>=5 and same>=.60*len(err))


def run():
    for f in (PLAN,L.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    start = process_time()
    rows = list(items())
    res = [stats(rows,j) for j in (0,1)]
    choice = next((j for j,r in zip((6,10),res,strict=True) if r['advance']),None)
    print(len(rows),res,choice)
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=_hash(ROOT/'rows.json.gz'),n=len(rows),
        stats=res,choice=choice,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
