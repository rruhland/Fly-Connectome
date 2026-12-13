"""Try to demonstrate an actual legal return on the remaining TT2260 low shot."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2364_response_audit as H, tt2240_full_drive as W
from .tt4_transfer_trial import _hash,_read,_write

C,U,G = H.C,H.C.U,H.C.G
S,B = C.S,C.B
ROOT = Path('artifacts/tt2365_last_arrival')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'attempts.npz'
SEED = 23651213
MODES = ('stage','usual')
I = 1


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(H.__file__),Path(W.__file__),C.PLAN,C.DATA,H.ROOT/'summary.json',
             S.P.B.RESULT,S.P.B.ROOT/'summary.json',S.P.B.ROOT/'effects.json']
    pins = {**_read(C.PLAN)['pins'],**S.W.T.G.B.A.pins(files)}
    _write(PLAN,dict(pins=pins,seed=SEED,modes=MODES,
        method='Historical 9990 reply three. Neither TT2264 nor TT2360 nor '
        'TT2363 had a winning stroke on this one. Compare staged and usual '
        'joint commands. Eight batches of 32 innovations shared between '
        'conditions. Rank unsuccessful attempts by distance to a desired '
        'departure, with preference for strong drives. Stop on first winning '
        'batch. Check both onset height shifts on nominal winners only. '
        'Actual joint trials, no use at deployment. No fresh score. '
        'Seek any legal return to the original delivery.'))


def motion(mode,ref,limits,q,eta,z):
    if mode=='usual':
        return S.P.T.motion(ref,limits,q,eta,z)
    return W.sweep(dict(ref=ref),limits,q,eta,z,W.C.A.J)


def grade(s):
    v = s['exit'][:,2:5]
    gap = np.linalg.norm(s['approach'][:,1:4]-s['approach'][:,4:7],axis=1)
    dist = np.linalg.norm((v-[0.,3.5,3.8])/[1.,.9,1.1],axis=1)
    return np.where(s['exit'][:,1]>0,dist,7+20*gap)-20*s['legal'].astype(float)


def generate(measure):
    rng = np.random.default_rng(SEED)
    history = []
    start = np.zeros(10)
    cov = np.eye(10)
    for i in range(8):
        z = start+rng.normal(size=(32,10))@np.linalg.cholesky(cov).T
        z[0] = start
        s = measure(z)
        loss = grade(s)
        history.append(dict(z=z,loss=loss))
        if s['legal'].any():
            break
        elite = z[loss.argsort(kind='stable')[:7]]
        start = elite.mean(0)
        cov = .22*cov+.78*np.cov(elite.T)+.012*np.eye(10)
    return {k:np.concatenate([r[k] for r in history]) for k in history[0]}


def run(slot):
    design()
    a,m,sim = S.L.setup(int(slot))
    r,c,latch,ref,q,eta,*_ = S.cases(m)[I]
    assert (r['launch'],r['leg'])==(9990,3)
    rows = {}
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for mode in MODES:
            seen = []
            def measure(z):
                u = motion(mode,ref,m.limits,q,eta,z)
                s,v = B.C.trial(a,sim,c,latch,u)
                seen.append(dict(motion=v,**{k:s[k] for k in ('exit','legal','approach','landing')}))
                return s
            h = generate(measure)
            h.update({k:np.concatenate([s[k] for s in seen]) for k in seen[0]})
            win = h['legal'].astype(bool)
            shifts = np.zeros((len(win),2),bool)
            if win.any():
                u = motion(mode,ref,m.limits,q,eta,h['z'][win])
                for j,dz in enumerate([-.001,.001]):
                    shifts[win,j] = S.D.score(a,sim,S.A.shifted(a,c,dz),latch,u)['legal']
            h.update(shifts=shifts)
            rows.update({mode+'_'+k:v for k,v in h.items()})
            print(mode,int(win.sum()),len(win),int(shifts.all(1).sum()),h['loss'].min(),flush=True)
    np.savez_compressed(DATA,**rows,prefix=r['prefix'],ref=ref,q=q,eta=eta,limits=m.limits)


if __name__=='__main__':
    run(sys.argv[1])
