"""CL1658. Learn depth and direction of coordinated lifts from ball movement."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import feedback_practice as train
from .feedback_practice import run, law, fork, ref, src
from .pair_leverage import check_commands

ROOT = Path('artifacts/cl1658_departure_motion')
GFILE = ROOT.parent/'cl666_motion_frame/results.json'
G = -json.loads(GFILE.read_bytes())['symmetric'][0][3]
TIMES = np.array([8.,5.,2.,-1.,-4.,-7.,-10.])
WIDTH = 8*len(TIMES)
MODES = ('carrier','learned','blind','reverse','fixed','reset')


def lateral(track, obs, low):
    """Keep the early arc. Use measurements only as they arrive."""
    for pt in obs['samples']:
        if pt and pt['t'] <= low+.136 and (not track or pt['t']>track[-1][0]):
            track.append((pt['t'],pt['y']))
    if not track:
        return np.zeros(3)
    def slope(points):
        if len(points)<2:
            return 0.
        dt = points[-1][0]-points[0][0]
        return (points[-1][1]-points[0][1])/max(.030,dt)
    incoming = slope([x for x in track if x[0]<=low+.010])
    latest = slope(track[-2:])
    return np.clip([track[-1][1]/.025,latest/.18,(latest-incoming)/.20],-1.5,1.5)


def features(h,ratio,side):
    b = np.exp(-.5*((np.clip(h,-20.,12.)-TIMES)/1.55)**2)
    b /= max(1.,b.sum())
    return b,np.r_[1.,side,np.clip((ratio-.65)/.15,-1.5,1.5)]


def prepare(e):
    track = []
    base,blind = [],[]
    for t in e['frames']:
        o,c = t['opening'],t['choice']
        side = lateral(track,t['obs'],o['time']-2*o['rise']/G)
        phase,a = features(c['originalH'],c['ratio'],side)
        base.append(phase[:,None]*a)
        blind.append(phase)
    e['inputs'] = np.array(base).reshape(-1,len(TIMES)*5)
    e['phases'] = np.array(blind).reshape(-1,len(TIMES))


def motor(e,w):
    # First five coefficients control common effort. Last three vary with
    # measured response, common tracking error and joint leverage respectively.
    a = w.reshape(-1,len(TIMES),8)
    x = np.broadcast_to(e['x'],(len(w),*e['x'].shape)).copy()
    if len(e['frames']):
        d = e['inputs']@a[:,:,:5].reshape(len(w),-1).T
        extra = e['phases']@a[:,:,5:]
        x[:,:,2::11] += d.T[:,:,None]+extra[:,:,2:]*np.arange(-1.,2.)
        x[:,:,3::11] += extra[:,:,:1]
        x[:,:,7::11] += extra[:,:,1:2]
    return x


def source():
    # Only add a terminal distance receipt to an otherwise empty record slot.
    s = original(fork)
    old = 'if(r>.076) return count;'
    new = 'if(r>.076){ if(count<limit) hits[7*count+2]=r; return count; }'
    assert s.count(old)==1
    return s.replace(old,new)


original = law.source


def response(e,i):
    p = e['p'][i%2].copy()
    if i>=2:
        p[106] = 0.
    return p


def reward(e,y,u):
    n = run.fit.prev.count(y,e['deadline'])
    v,z,d,t = np.moveaxis(y[:,1:4,:4],-1,0)
    # The empty time slot still distinguishes a radial miss from a censored
    # crossing. A hit on the held tail never earns task credit.
    active = (t>0)&(t<e['deadline'])
    err = np.where(d>0,np.clip(d/.076,0.,2.5),1.5)
    energy = np.clip((z-.045)/.026,-1.,1.)
    lift = np.clip((v-.05)/.15,-1.,1.)
    m = active*(1.+energy+.6*lift)-.95*err
    quality = .8*m[:,0]+1.25*(n>=1)*m[:,1]+.55*(n>=2)*m[:,2]
    a = np.diff(u[:,e['r']['start']-2:e['stop']+1,1:4],n=2,axis=1)
    score = (2.3*n+1.8*(n>=2)+quality-2.3*np.maximum(0,n[0]-n)
             -.055*np.mean(a*a,axis=(1,2)))
    return score,n


def evaluate(play,sim,data,w):
    scores,hits = [],[]
    for hist in data:
        memory = [run.start(len(w)) for _ in range(4)]
        for e in hist:
            x = motor(e,w)
            values = []
            for i,m in enumerate(memory):
                p = response(e,i)
                u,q = play(p,e,x,m)
                y = sim(p,u,e['setup'])
                values.append(reward(e,y,u))
            z,n = map(np.stack,zip(*values))
            scores.append(.75*z.mean(0)+.25*z.min(0))
            hits.append(n)
    return np.mean(scores,axis=0),np.array(hits)


def train_actor(play,sim,data):
    rng = np.random.default_rng(165800)
    center = best = np.zeros(WIDTH)
    init = std = np.tile([1.,1.2,1.9,1.5,1.,.65,1.,.6],len(TIMES))
    log = []
    for epoch in range(32):
        d = rng.normal(size=(13,WIDTH))*std
        w = np.vstack([np.zeros(WIDTH),best,center,center+.5*d[0],center+d,center-d])
        scores,n = evaluate(play,sim,data,w)
        elite = np.argsort(-scores,kind='stable')[:6]
        i = elite[0]
        best = w[i].copy()
        center = .22*center+.78*w[elite].mean(0)
        std = np.maximum(.12*init,.52*std+.48*w[elite].std(0))
        if epoch%8==7:
            std = np.maximum(std,.45*init)
        log.append(dict(epoch=epoch,value=scores[i],old=scores[0],hits=n.sum(0)[:,[0,i]].tolist(),
            pairs=(n>=2).sum(0)[:,[0,i]].tolist(),lost=int(np.maximum(0,n[:,:,0]-n[:,:,i]).sum()),
            cpu=ref.job.cpu()))
        if epoch%4==3:
            print(log[-1],flush=True)
    return dict(w=best.tolist(),log=log)


def practice():
    files = [ROOT/'PROTOCOL.md',Path(__file__),GFILE,Path(train.__file__),Path(train.alt.__file__),
             Path(check_commands.__code__.co_filename),*run.sources()]
    data = list(train.histories(files,False))
    assert sum(map(len,data))==56
    for hist in data:
        for e in hist:
            prepare(e)
    with patch.object(law,'source',lambda _:source()),run.runtime() as play,law.runtime(fork) as sim:
        result = train_actor(play,sim,data)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(result,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    practice()
