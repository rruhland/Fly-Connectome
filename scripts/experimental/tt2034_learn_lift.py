"""Distill geometric contact teachers into a mirrored camera-to-posture readout."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2032_rising_stroke as T
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2034_learn_lift')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'readout.npz'
G,W,L = T.G,T.W,T.L


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (T,L,G,W.V,W.V.R,W.M)]
    paths += [Path(__file__),T.PLAN,T.ROOT/'summary.json',L.PLAN,G.LIMITS,W.PLAN]
    for m in W.GROUPS[:3]:
        paths += [m.ROOT/'summary.json']+[Path(r['f']) for r in _read(m.ROOT/'summary.json')['rows']]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),
        method='Fit TT2031 1.15 s contact posture and clock on first 133 only. '
        'Teacher observes true incoming flight. Regress residual to a mirrored '
        'optical heuristic using kernel ridge on public onset. Keep near-side '
        'wrist polarity by folding modulo pi. No rollout, search or teacher data '
        'in the direct player. Evaluate against geometric teachers on 87 separate '
        'previously examined arrivals. For 15 gaps substitute public readout '
        'into each selected TT2032 program. No deployment credit for oracle z.'))


def prior(x):
    side,h,dt,vx,vy,vz = W.V.flight(x)
    s = 1 if side<0 else -1
    pan = np.arcsin(np.clip(abs(side)/.40,0,.96))
    wrist = np.clip(.86+.11*vz,.65,1.24)
    roll = -np.arctan2(.64*np.sin(pan),np.cos(pan))
    at = dt*60+(.40*np.cos(pan)-.25)*60/max(2.,-vy*.88)
    return s,np.array([abs(side)/.09,h/.07,s*vx/1.2,vy/1.25,vz/1.1]),np.array(
        [pan,-1.74532925,-1.69,wrist,roll,at])


def kernel(x,y):
    return np.exp(-np.sum((x[:,None,:]-y[None,:,:])**2,axis=-1)/8.)


def predict(x,data,fit=True):
    s,key,v = prior(x)
    if fit:
        v += (kernel(key[None],data['keys'])@data['coef'])[0]
    v[0] *= s
    v[4] = data['center']+s*v[4]
    return v[:5],float(v[5])


def train():
    arm = W.V.R.Arm()
    center = float(np.pi/2-np.arctan2(*arm.coef[-2:,1][::-1]))
    with np.load(G.LIMITS) as d:
        limits = d['limits']
    bank = G.sample(arm,limits)
    keys,residual,goals = [],[],[]
    for m in W.GROUPS[:3]:
        for r in _read(m.ROOT/'summary.json')['rows']:
            pt = G.D.read(Path(r['f']))['points'][r['point']]
            w = pt['windows'][r['leg']]
            t = w['ticks'][0]
            b = pt['placements']['delivered'][r['leg']]['near_bounce']
            sep = next(e for e in pt['events'] if e['time']>=b['time'] and
                       e.get('collider')=='table' and e['kind']=='separation')
            _,d = G.fit(arm,limits,bank,t,sep,sep['time']-w['t']/60)
            s,key,v = prior(t['x'])
            p = np.r_[d['q'][0],d['ticks'][0]]
            p[0] *= s
            p[4] = s*(p[4]-center)
            p[4] -= np.pi*round((p[4]-v[4])/np.pi)
            keys.append(key)
            residual.append(p-v)
            goals.append(p)
    assert len(keys)==W.N
    x = np.array(keys)
    w = np.linalg.solve(kernel(x,x)+.12*np.eye(len(x)),residual)
    return dict(keys=x,coef=w,center=center,goals=goals)


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    with patch.object(G,'aim',lambda x,v:G.unit(L.outgoing(x,1.15)-v)):
        fit = train()
    np.savez_compressed(DATA,**fit)
    rows = _read(G.M.ROOT/'summary.json')['rows']
    d = L.load()
    gaps = np.array([not r['outcomes'][-1] for r in rows])
    stats = {}
    with np.load(G.LIMITS) as data:
        limits = data['limits']
    for mode in ('prior','learned'):
        errors = []
        for i,(r,p,w,sep) in enumerate(G.records()):
            q,t = predict(w['ticks'][0]['x'],fit,mode=='learned')
            errors.append(abs(np.r_[q-d['q'][i,2,0],t-d['ticks'][i,2,0]]))
        stats[mode] = dict(all=np.median(errors,axis=0).tolist(),gaps=np.median(
            np.array(errors)[gaps],axis=0).tolist())
    _write(ROOT/'summary.json',dict(plan=_hash(PLAN),data=_hash(DATA),median=stats))
    print(stats)


if __name__=='__main__':
    design()
    run()
