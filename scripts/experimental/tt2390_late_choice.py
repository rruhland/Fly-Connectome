"""How many low shots still have a solution when the camera sees the rebound?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2353_shared_strokes as C
from .tt4_transfer_trial import _read,_write,_hash

S = C.S
ROOT = Path('artifacts/tt2390_late_choice')
PLAN = ROOT/'protocol.json'


def observations():
    for g,_,r,p,w in list(C.D.B.V.records())[14:34]:
        first = next(j for j,t in enumerate(w['ticks']) if t['x'] is not None and t['x'][5]>0.)
        yield dict(launch=r['launch'],leg=r['leg'],prefix=r['prefix'],panel=r['panel'],first=first)


def design():
    ROOT.mkdir()
    p = _read(C.PLAN)
    files = [Path(__file__),C.PLAN,C.BANK,C.BANK.with_suffix('.json'),Path(C.__file__),
             Path(S.__file__),Path(S.P.T.__file__),Path(C.D.B.V.__file__)]
    p['pins'].update(S.W.T.G.B.A.pins(files))
    _write(PLAN,dict(pins=p['pins'],items=list(observations()),
        method='Diagnostic. Twenty historical low arrivals from TT2280 and '
        'TT2290. Keep TT2051 until the first upward optical velocity or '
        'two more ticks (another exposure), then track each of the 329 '
        'TT2353 reference paths as quickly as joint command bounds allow. '
        'Compare the very same bank from onset. Include unchanged TT2051. '
        'Measure the hindsight union and same-action survival across two '
        'height shifts. Recorded optical trigger only sets timing, held fixed '
        'on perturbations. No assumption of identical closed-loop observations.',
        gate='Invest in learning a late correction if first upward sample '
        'retains at least 75 percent of the nominal rescues available from '
        'onset and offers at least four additional paired successes over '
        'unchanged TT2051. Never count hindsight as deployed performance.'))


def splice(u,delay):
    # Units are per-joint command increments. All paths start at the same reference.
    if not delay:
        return u.copy()
    out = np.empty_like(u)
    out[:,:delay] = u[0,:delay]
    deficit = np.sum(u[:,:delay]-out[:,:delay],axis=1)
    for tick in range(delay,u.shape[1]):
        desired = u[:,tick]+deficit
        out[:,tick] = np.clip(desired,-.8,.8)
        deficit = desired-out[:,tick]
    np.testing.assert_array_equal(out[0],u[0])
    return out


def evaluate(a,sim,c,latch,u):
    win = S.D.score(a,sim,c,latch,u)['legal'].astype(bool)
    paired = np.zeros((len(u),2),bool)
    if win.any():
        for j,dz in enumerate((-.001,.001)):
            paired[win,j] = S.D.score(a,sim,S.A.shifted(a,c,dz),latch,u[win])['legal']
    return np.column_stack([win,paired])


def run(slot):
    slot = int(slot)
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with np.load(C.BANK) as f:
        bank = f['z']
    assert bank.shape==(329,10)
    a,m,sim = S.L.setup(slot)
    cases = S.cases(m)[14:]
    assert len(cases)==len(p['items'])==20
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,20,3):
            r,c,latch,ref,q,eta,base,*_ = cases[i]
            item = p['items'][i]
            assert item['prefix']==r['prefix']
            u = S.P.T.motion(ref,m.limits,q,eta,np.vstack([base,bank]))
            j = item['first']
            y = np.stack([evaluate(a,sim,c,latch,splice(u,d)) for d in (0,j,j+2)])
            assert (y[:,0]==y[0,0]).all()
            rows.append(dict(i=i,y=y,eta=eta))
            print(i,j,y[:,:,0].sum(1),y.all(2).sum(1),flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
