"""Learn across low shots with a shared parameterization for the base sweep."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from scipy.stats import qmc
from . import tt1821_low_flights as L, tt1550_departure as B
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1822_low_swing')
PLAN = ROOT/'protocol.json'
D,P = L.D,L.P
N = 32


def design():
    ROOT.mkdir()
    assert not _read(L.ROOT/'summary.json')['errors']
    files = [Path(__file__),Path(L.__file__),Path(B.__file__),L.PLAN,L.DATA,L.ROOT/'summary.json',
             B.H.C.S.R.MODEL,P.V.C.L.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='32 shared low swings and 32 TT1550 generic swings on all TT1821 '
        'shots. Learn one movement per family by most awards minus one additional '
        'penalty per displaced win, ties by index. Test on the later four panels. '
        'Also record hindsight coverage and touches. Historical test after grouping '
        'by public onset. No teacher information beyond player observations to '
        'generate strokes. Baseline signed tape checked for each arrival.',
        gate='Proceed if the learned low sweep beats the selected generic by at '
        'least two and adds two over prior while losing at most one original win, '
        'or has at least five extra recoverable faults over generic for learning.'))


def programs():
    z = 2*qmc.Sobol(10,scramble=True,seed=18221212).random_base2(5)-1
    z[0] = 0.
    return z


def swing(x,ref,limits,coef,z):
    """Bring the paddle low, accelerate pan outward through the expected arrival."""
    z = np.atleast_2d(z)
    lateral,height,dt = L.V.flight(x)[:3]
    sign = 1. if lateral<0 else -1.
    stride,lo,hi = limits[:,:5]
    pan = np.arcsin(min(.975,abs(lateral)/.417))
    roll = np.arccos(np.sin(sign*pan)*.83)-np.arctan2(*coef[-2:,1][::-1])
    eta = np.clip(60*dt,8,28)
    pitch = .95+1.5*(max(.90,height)-.97)
    begin = np.array([sign*pan,lo[1],lo[2],pitch,roll])
    initial = begin+z[:,:5]*[sign*.22,.08,.11,.28,sign*.18]
    final = begin+z[:,5:]*[sign*.24,.13,.19,.22,sign*.18]+[sign*.12,0.,.02,.05,0.]
    goal = np.broadcast_to(ref[:5],initial.shape).copy()
    actions = np.zeros((len(z),32,5))
    for j in range(min(32,round(eta)+4)):
        f = np.clip((j+1-(eta-8))/6,0.,1.)
        target = np.clip((1-f)*initial+f*final,lo,hi)
        actions[:,j] = np.clip((target-goal)/stride,-.8,.8)
        goal += actions[:,j]*stride
    return actions


def run(slot,held):
    held = int(held)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coef = B.H.C.S.R.Arm().coef
    z = programs()
    rows,records = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in L.cases(m,held):
            t = w['ticks'][0]
            args = t['x'],t['ref'],m.limits,coef
            u = np.concatenate([D.tape(pt,w['t'])[None],swing(*args,z),B.motion(*args,z*1.5)])
            out = D.score(a,sim,c,latch,u)
            assert out['legal'][0]==r['paid'] and bool(out['approach'][0,18])==r['touched']
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],x=t['x'],
                             q=t['q'],ref=t['ref']))
            records.append({k:out[k] for k in ('legal','approach','exit','landing')})
            print(held,r['launch'],np.flatnonzero(out['legal']),flush=True)
    assert len(rows)==(24 if held else 18)
    data = ROOT/f'trials-{held}.npz'
    np.savez_compressed(data,z=z,limits=m.limits,coef=coef,**{k:np.stack([v[k] for v in records]) for k in records[0]})
    _write(ROOT/f'cases-{held}.json',dict(rows=rows,data=_hash(data),protocol=_hash(PLAN)))


def load(held):
    s = _read(ROOT/f'cases-{held}.json')
    f = ROOT/f'trials-{held}.npz'
    assert s['protocol']==_hash(PLAN) and s['data']==_hash(f)
    with np.load(f) as d:
        return s['rows'],dict(d)


def report(y,v):
    selected = int(np.argmax(y.sum(0)-((~y)&v[:,None]).sum(0)))
    return dict(selected=selected,coverage=int(np.sum(y.any(1)&~v)),
                totals=y.sum(0).tolist(),lost=(~y&v[:,None]).sum(0).tolist())


def summarize():
    a,b = [load(j)[1] for j in (0,1)]
    results = {}
    for k,i in [('low',1),('generic',1+N)]:
        pair = []
        for d in (a,b):
            y = d['legal']
            r = report(y[:,i:i+N],y[:,0])
            r.update(prior=int(y[:,0].sum()),touches=(d['approach'][:,i:i+N,18]>0).sum(0).tolist())
            pair.append(r)
        tr,te = pair
        j = tr['selected']
        results[k] = dict(train=tr,held=te,index=i+j,score=te['totals'][j],lost=te['lost'][j])
        print(k,j,[(v['prior'],v['totals'][j],v['lost'][j],v['coverage'],max(v['totals'])) for v in pair])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
