"""CL1612. Practice direct commands with causal encoder feedback and settling loss."""
from pathlib import Path
import json
import numpy as np

from . import drive_loop as run, response_revisit as alt
from .drive_loop import ref, src, fit, law, fork, SIGNS

ROOT = Path('artifacts/cl1612_feedback_practice')
TIMES = np.array([8.,4.,1.,-3.,-7.,-12.])
WIDTH = 14*len(TIMES)
BATCH = 32
ARMS = ('usual','exchange')


def phases(e):
    h = np.array([a['choice']['originalH'] for a in e['frames']])
    phase = np.exp(-.5*((np.clip(h,-15.,10.)[:,None]-TIMES[None])/2.45)**2)
    return phase/phase.sum(1,keepdims=True)


def values(e,w):
    a = np.broadcast_to(e['x'],(len(w),*e['x'].shape)).copy()
    h = phases(e)@np.asarray(w).reshape(-1,len(TIMES),14)
    raw = a[:,:,2:].reshape(len(w),len(e['x']),3,11)
    raw += h[:,:,:11,None].swapaxes(-1,-2)
    raw[:,:,:,0] += h[:,:,11:]
    return a


def histories(files,screen):
    for episodes in run.histories(files,screen):
        for e in episodes:
            e['setup'] = law.calibration(e['panel'] if screen else 'constant',e['r']['params'][109],2.,0.)
            e['p'] = (np.array(e['r']['params']),alt.exchange(e['r']['params']))
        yield episodes


def measurements(e,q,u,y,p):
    n = fit.prev.count(y,e['deadline'])
    stop = e['stop']
    start = e['r']['start']
    v,z,d,t = np.moveaxis(y[:,1:4,:4],-1,0)
    margin = (t>0)*(t<e['deadline'])*(.5+np.clip((z-.045)/.045,-1.,1.)
         +.28*np.clip(v/.18,-1.,1.)-.62*(d/.076)**2)
    quality = .7*margin[:,0]+(n>0)*margin[:,1]+.6*(n>1)*margin[:,2]
    if stop+16>u.shape[1]:
        # Continue the physical hold for grading only. The observer receives no extra reads.
        padded = np.pad(u,((0,0),(0,stop+16-u.shape[1]),(0,0)),mode='edge')
        q = np.stack([run.audit.archive.measured(p,t)[:,1:4] for t in padded])
    tail = np.linalg.norm(np.diff(q[:,stop:stop+16,:3],axis=1),axis=2).sum(1)
    accel = np.diff(u[:,start-2:stop+1,1:4],n=2,axis=1)
    fatigue = np.mean(accel*accel,axis=(1,2))
    value = (2.6*n+1.1*(n>=2)+quality-2.2*np.maximum(0,n[0]-n)
             -.045*fatigue-.18*tail-.42*np.maximum(0.,tail-1.3)**2)
    return value,n,tail


def practice(play,sim,data,w):
    values_out,returns,misses,travel = [],[],[],[]
    # Every test condition has an independent motor history with one state per candidate.
    for history in data:
        states = {(i,s):run.start(len(w)) for i in range(2) for s in SIGNS}
        for e in history:
            x = values(e,w)
            group = []
            for key,state in states.items():
                i,s = key
                p = e['p'][i].copy()
                p[106] = s
                u,q = play(p,e,x,state)
                y = sim(p,u,e['setup'])
                group.append(measurements(e,q,u,y,p))
            score,n,tail = map(np.stack,zip(*group))
            values_out.append(.64*score.mean(0)+.36*score.min(0))
            returns.append(n)
            misses.append(np.maximum(0,n[:,:1]-n).sum(0))
            travel.append(tail)
    peak = np.max(travel,axis=(0,1))
    reward = np.mean(values_out,axis=0)-.08*np.maximum(0.,peak-1.5)
    return reward,np.sum(returns,axis=0),np.sum(misses,axis=0),peak


def train(play,sim,data):
    rng = np.random.default_rng(161200)
    center = best = np.zeros(WIDTH)
    sd = np.tile(np.array([.46,.65,.60,.7,.42,.55,.55,.53,.88,1.15,1.,.44,.44,.44]),6)
    scale = sd.copy()
    trace = []
    for epoch in range(36):
        delta = rng.normal(size=(14,WIDTH))*sd
        w = np.vstack([np.zeros(WIDTH),best,center,center+.5*delta[0],center+delta,center-delta])
        assert len(w)==BATCH
        scores,hits,lost,tail = practice(play,sim,data,w)
        elite = np.argsort(-scores,kind='stable')[:6]
        first = elite[0]
        center = .22*center+.78*w[elite].mean(0)
        sd = np.maximum(.11*scale,.5*sd+.50*w[elite].std(0))
        if epoch%9==8:
            sd = np.maximum(sd,.48*scale)
        best = w[first].copy()
        trace.append(dict(epoch=epoch,score=float(scores[first]),original=float(scores[0]),
                 before=hits[:,0].tolist(),after=hits[:,first].tolist(),displaced=int(lost[first]),
                 tail=[float(tail[0]),float(tail[first])],cpu=ref.job.cpu()))
        if epoch%4==0:
            print(trace[-1],flush=True)
    return best,trace


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(alt.__file__),*run.sources()]
    data = list(histories(files,False))
    assert sum(map(len,data))==56
    with run.runtime() as play,law.runtime(fork) as sim:
        w,trace = train(play,sim,data)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(pins=src.pins(files),trace=trace,w=w.tolist(),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
