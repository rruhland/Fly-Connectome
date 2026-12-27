"""CL1849. Offline simulation and command preparation. No Desk observations."""
import numpy as np
from . import response_library as model
from . import relative_inverse_score as table

COUNT = 256
SEED = 1849000


def random_path(rng):
    goal = np.zeros(3)
    pos = np.zeros(3)
    v = np.zeros(3)
    u = []
    for j in range(table.N):
        if j%5==0:
            goal = rng.uniform(-30.,30.,3)
        v = table.motor.bounded(.4*(goal-pos),pos,v,np.zeros(3),4)
        pos = pos+v
        u.append(v)
    return np.pad(np.array(u),((0,table.HOLD),(0,0)))


def requests():
    games,_ = table.requests(table.DONOR)
    rows = [(i,n,k,np.diff(t[:,1:4],axis=0,prepend=np.zeros((1,3))))
            for i,g in enumerate(games) for n,k,t in g]
    # Hold whole games and all overlapping point IDs out of arm acquisition.
    split = len(games)//2
    used = {k for i,n,k,u in rows if i<split}
    train = [(n,u) for i,n,k,u in rows if i<split]
    evaluation = [(n,u) for i,n,k,u in rows if i>=split and k not in used]
    assert len(train)>=8 and len(evaluation)>=3
    return train,evaluation


def wave(omega,lag,damping,gain):
    t = np.maximum(0.,np.arange(1,17)-lag)*omega
    b = np.sqrt(1.-damping*damping)
    return gain*(1.-np.exp(-damping*t)*(np.cos(b*t)+damping*np.sin(b*t)/b))


def actuate(u,response):
    # Step response to each past change. No residual from a recorded installation.
    q = np.stack([np.convolve(v,np.pad(w,(0,len(u)),mode='edge'))[:len(u)]
                  for v,w in zip(u.T,response,strict=True)],axis=1)
    return u,np.vstack([np.zeros(3),np.floor(q+.5)])


def train_library(train):
    rng = np.random.default_rng(SEED)
    broad,random,narrow,indices = [],[],[],[]
    shape = (3,1)
    base = np.broadcast_to(wave(1.25,1.,.72,1.),(3,16))
    for _ in range(COUNT):
        law = wave(rng.uniform(.55,2.3,shape),rng.uniform(.1,2.5,shape),
                   rng.uniform(.40,.94,shape),rng.uniform(.76,1.12,shape))
        ix = rng.choice(len(train),8,replace=False)
        indices.append(ix)
        selected = [train[j][1] for j in ix]
        broad.append(model.acquire([actuate(u,law) for u in selected]))
        narrow.append(model.acquire([actuate(u,base) for u in selected]))
        random.append(model.acquire([actuate(random_path(rng),law) for _ in range(8)]))
    return dict(broad=np.stack(broad),narrow=np.stack(narrow),random=np.stack(random)),indices


def hidden(rng,slow):
    # Damped discrete joint dynamics with delayed, rate-limited actuation.
    return dict(lag=rng.integers(1 if slow else 0,4 if slow else 2,3),
                gain=rng.uniform(.77,1.13,3),slack=rng.uniform(.15,1.25,3),
                speed=rng.uniform(6.,16.,3),omega=rng.uniform(.55,.95,3) if slow else rng.uniform(1.,1.62,3),
                decay=rng.uniform(.40,.95,3))


def test_motion(law,u):
    targets = np.vstack([np.zeros(3),np.cumsum(u,axis=0)])
    out = [np.zeros(3)]
    q,v,g = np.zeros((3,3))
    for j in range(1,len(targets)):
        delayed = targets[np.maximum(0,j-law['lag']),np.arange(3)]*law['gain']
        g = np.clip(g,delayed-law['slack'],delayed+law['slack'])
        for _ in range(8):
            v += (law['omega']**2*(g-q)-2*law['decay']*law['omega']*v)/8.
            v = np.clip(v,-law['speed'],law['speed'])
            q += v/8.
        out.append(np.floor(q+.5))
    return np.stack(out)


def simulated(evaluation):
    rng = np.random.default_rng(SEED+1)
    for g in range(18):
        a,b = hidden(rng,g%2),hidden(rng,1-g%2)
        indices = iter(rng.choice(len(evaluation),3,replace=False))
        yield [(name,u,test_motion(law,u)) for law,play in zip((a,a,b,b,a,a),(1,0,0,1,1,0),strict=True)
               for name,u in [evaluation[next(indices)] if play else ('other',random_path(rng))]]
