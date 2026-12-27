"""CL1688. Train a shared preparation and separate direct per-joint corrections."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import opening_tree as films, shared_opening as shared, early_material as marks
from . import contact_span_screen as screen
from .contact_span import prior,train,timing,run,motor,ref,law,fork,src

ROOT = Path("artifacts/cl1688_branch_rates")
EARLY = [8.,5.,2.]
LATE = [3.,0.,-3.,-6.,-9.,-12.,-15.,-18.]
DIM = len(EARLY)+2+2*len(LATE)
FIT = shared.ROOT/'fit.json'
BUDGET = (64,14)
MODES = ('fast','delay')


def evidence(frames):
    first = None
    for i,f in enumerate(frames):
        for p in f['obs']['samples']:
            if not p:
                continue
            if first is None:
                if p['vz']>0:
                    first = p
            elif p['t']>first['t']:
                o = frames[0]['opening']
                speed = o['rise']/o['ratio']
                return i,float(np.sqrt(marks.segment(first,p))/speed)
    return len(frames),None


def design(e,mode):
    """Every row uses just the current clock and observations received so far."""
    if mode not in ('fast','delay','reverse'):
        raise ValueError('Unknown evidence')
    frames = e['frames']
    a = np.zeros((len(frames),DIM))
    if frames:
        h = [f['choice']['originalH'] for f in frames]
        k = e['cut']-e['r']['start']
        a[:k,:3] = prior.basis(h[:k],EARLY)
        i,ratio = evidence(frames[:k])
        if mode!='delay' and i<k:
            a[i:k,3+int((ratio>.68)^(mode=='reverse'))] = 1.
        if k<len(h):
            j = 5+len(LATE)*int(e['ratio']>.71)
            a[k:,j:j+len(LATE)] = prior.basis(h[k:],LATE)
    return a


def baseline(e):
    early,late = prior.repertoire()
    band = e['cut']<e['stop'] and e['ratio']>.71
    return prior.rates(e,early[[20]],late[[95 if band else 0]])[0]


def rates(x,z,w):
    out = np.broadcast_to(x,(len(w),*x.shape)).copy()
    out[:,:,2::11] += z@w
    return out


def turns(q):
    velocity = np.diff(q,axis=1)*30.
    ids = np.arange(1,velocity.shape[1]+1)[None,:,None]
    index = np.maximum.accumulate(np.where(abs(velocity)>3.,ids,0),axis=1)
    direction = np.take_along_axis(np.sign(velocity),np.maximum(index-1,0),axis=1)
    direction[index==0] = 0.
    change = direction[:,:-1]*direction[:,1:]<0
    last = np.maximum.accumulate(np.where(change,ids[:,1:],0),axis=1)
    return (change[:,1:]&(last[:,:-1]>0)&(ids[:,2:]-last[:,:-1]<=3)).sum((1,2))


def motion(e,q):
    start,end = e['r']['start'],e['stop']
    active = q[:,start-1:end]
    rapid = turns(active)
    accel = np.diff(q[:,start-1:end+1],n=2,axis=1)
    settle = np.linalg.norm(np.diff(q[:,end:end+16],axis=1),axis=2).sum(1)
    return .24*rapid+3.*np.mean(accel**2,axis=(1,2))+.14*settle+.2*np.maximum(0.,settle-1.4)**2


def utility(y,end):
    speed,rise,radius,time = np.moveaxis(y[:,1:6,:4],-1,0)
    valid = (time>0)&(time<end)
    margin = np.minimum((speed-.05)/.11,(rise-.045)/.023)
    powered = valid&(speed>.05)&(rise>=.045)
    n = np.cumprod(powered,axis=1)
    prev = np.column_stack([np.ones(len(y)),n[:,:-1]])
    clearance = np.clip(1.-radius/.076,-1.,1.)
    effect = np.where(valid,np.clip(margin,-1.,1.)+.35*clearance,
                      np.where(radius>0,-1.+.35*clearance,-1.4))
    secure = np.cumprod(valid&(speed>.05)&(rise>=.050),axis=1)
    return 2.5*n[:,0]+2.1*n.sum(1)+.95*secure.sum(1)+.8*(effect*prev).sum(1)


@contextmanager
def runtime():
    with (patch.object(law,'source',lambda _:motor.source()),run.runtime() as play,
          law.runtime(fork) as sim):
        yield play,sim


def training(play,mode,files):
    data = []
    for load in (films.old.switch,films.film.histories):
        for history in load(files):
            bank = run.start(2)
            for e in history:
                if not e['frames']:
                    continue
                x,z = baseline(e),design(e,mode)
                for j,p in enumerate([e['p'][0],train.alt.exchange(e['p'][0])]):
                    m = bank[j:j+1]
                    data.append((e,p,x,z,m.copy()))
                    play(p,e,x[None],m)
    assert len(data)==90
    return data


def evaluate(play,sim,batch,w):
    scores = []
    for e,p,x,z,m in batch:
        u,q = play(p,e,rates(x,z,w),np.repeat(m,len(w),axis=0))
        motor.check_commands(e,u)
        discounted = []
        for t in (-6,0,6):
            y = sim(timing.desynchronize(p,t),u,e['setup'])
            discounted.append(utility(y,e['deadline']))
        scores.append(np.array(discounted)-motion(e,q))
    a = np.array(scores).reshape(-1,6,len(w))
    return (.55*a.mean(1)+.45*a.min(1)).mean(0)-.002*np.mean(w*w,axis=(1,2))


def candidates(rng,n,mean,std):
    shape = (n//2,DIM)
    local = rng.normal(size=(*shape,3))
    shared = rng.normal(size=(*shape,1))
    noise = (.65*local+.76*shared)*std
    return np.clip(np.concatenate((mean+noise,mean-noise)),-14.,14.)


def fit(mode):
    assert mode in MODES
    files = [ROOT/'PROTOCOL.md',Path(__file__),FIT,run.BASE,Path(films.__file__),
             Path(films.old.__file__),Path(train.alt.__file__),Path(marks.__file__),
             Path(prior.__file__),Path(timing.__file__),Path(motor.__file__),*run.sources()]
    leaf = json.loads(FIT.read_bytes())['tree']
    assert leaf['a']==20 and leaf['b']==[0,95]
    rng = np.random.default_rng(168800)
    n,epochs = BUDGET
    best = mean = np.zeros((DIM,3))
    std = np.full((DIM,3),3.)
    std[:3] = 1.6
    trace = []
    with runtime() as (play,sim):
        batch = training(play,mode,files)
        for j in range(epochs):
            w = np.concatenate(([best,mean],candidates(rng,n,mean,std)))
            value = evaluate(play,sim,batch,w)
            top = np.argsort(-value,kind='stable')[:10]
            assert np.isfinite(value).all()
            best = w[top[0]]
            trace.append(dict(best=best.tolist(),value=float(value.max()),
                              center=float(value[1]),prior=float(value[0]),spread=float(std.mean())))
            mean = .2*mean+.8*w[top].mean(0)
            std = np.maximum(.33,.48*std+.52*w[top].std(0))
            print(mode,j,trace[-1]['prior'],value.max(),ref.job.cpu(),flush=True)
    record = dict(mode=mode,budget=BUDGET,trace=trace,weights=best.tolist(),pins=src.pins(files),
                  cpu=ref.job.cpu())
    with (ROOT/f'{mode}.json').open('x') as f:
        json.dump(record,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    fit(sys.argv[1])
