"""Can measured responses near an attempted hit guide face acquisition?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2362_face_access as G, tt2163_inverse_contact as I
from .tt4_transfer_trial import _hash,_read,_write

U,T,S,B = G.U,G.T,G.S,G.U.B
ROOT = Path('artifacts/tt2363_local_response')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'probes.npz'
SEED = 23631213
MODES = ['fit','reverse','random']
SCALE = np.array([.026,.018,.09,.065,.48,.02])


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(I.__file__),G.PLAN,G.DATA,G.ROOT/'summary.json',U.ROOT/'summary.json']
    p = _read(G.PLAN)
    p['pins'].update(S.W.T.G.B.A.pins(files))
    _write(PLAN,dict(pins=p['pins'],modes=MODES,seed=SEED,
        method='Teacher only. On the 14 TT2361 practice arrivals use only the '
        'other arrivals’ winning movements as initial examples. Around each '
        'of eight promising measured approaches per arrival, fit a forward '
        'sensitivity in six contact effects to 10 joint coordinates from '
        'nearby movements. Ask for an interior strike and an outgoing arc. '
        'Try three step lengths for each seed, mirrored corrections and '
        'random directions matched in length. Never select with shifted '
        'outcomes. Native replays on unaltered and both 1 mm onset shifts. '
        'Historical acquisition, no policy, qualification or transfer claims.',
        gate='On the nine gaps require a paired survivor on at least three '
        'and two more such arrivals than either control. Separately check '
        'contact and nominal wins. Keep prior repertoire intact.'))


def propose(z,a,m,side,seed):
    e = I.effect(a,m,side)
    f = B.features(a,m)
    # Solve for the normal and surface speed that deliver the desired
    # impulse using the TT2162 approximate restitution and slip.
    v = m[:,3:6]
    impulse = np.c_[-m[:,0],np.full(len(z),2.60),np.full(len(z),4.70)]-v-[0.,.25,-.27]
    length = np.linalg.norm(impulse,axis=1)
    normal = impulse/length[:,None]
    speed = length/1.935+(normal*v).sum(1)
    target = np.column_stack([np.zeros(len(z)),np.full(len(z),-.045),
        normal[:,0]*side,normal[:,2],np.clip(speed,.3,1.95),np.full(len(z),.023)])
    residual = (target-e)/SCALE
    norm = np.linalg.norm(residual,axis=1)
    chosen = np.argsort(norm+.3*(~f['face']),kind='stable')[:8]
    moves = []
    rng = np.random.default_rng(seed)
    for j in chosen:
        dx,dy = z-z[j],(e-e[j])/SCALE
        w = np.exp(-.18*(dx**2).sum(1)-.11*(dy**2).sum(1))
        corr = np.linalg.solve((dx.T*w)@dx+.3*np.eye(10),(dx.T*w)@dy)
        step = corr@np.linalg.solve(corr.T@corr+.18*np.eye(6),residual[j])
        size = np.linalg.norm(step)
        step *= min(1.,1.75/max(size,1.e-10))
        rand = rng.standard_normal(10)
        rand *= np.linalg.norm(step)/np.linalg.norm(rand)
        moves.append(z[j]+np.array([step,-step,rand])[:,None,:]*np.array([.5,1.,1.5])[None,:,None])
    return np.stack(moves,axis=1),chosen


def prepare():
    d,b,_ = U.load()
    rows = []
    for i in range(S.N):
        ids = np.flatnonzero(~b['own'][i])
        z = b['z'][ids]
        moves,choose = propose(z,d['approach'][i,1+ids],d['motion'][i,1+ids],
                              np.sign(d['pose'][i,0]),SEED+i)
        rows.append(dict(moves=moves,source=ids[choose],start=z[choose],prefix=b['prefix'][i]))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def run(slot):
    design()
    data = prepare()
    a,m,sim = S.L.setup(int(slot))
    items = S.cases(m)
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(S.N):
            r,c,latch,ref,q,eta,*_ = items[i]
            assert data['prefix'][i]==r['prefix']
            z = data['moves'][i].reshape(-1,10)
            u = S.P.T.motion(ref,m.limits,q,eta,z)
            s,v = B.C.trial(a,sim,c,latch,u)
            w = s['legal'].astype(bool)
            shifts = np.zeros((len(z),2),bool)
            if w.any():
                for j,dz in enumerate((-.001,.001)):
                    shifts[w,j] = S.D.score(a,sim,S.A.shifted(a,c,dz),latch,u[w])['legal']
            rows.append(dict(win=w,shifts=shifts,approach=s['approach'],motion=v,exit=s['exit']))
            print(i,w.reshape(3,-1).sum(1),shifts.all(1).reshape(3,-1).sum(1),flush=True)
    np.savez_compressed(DATA,**data,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


if __name__=='__main__':
    run(sys.argv[1])
