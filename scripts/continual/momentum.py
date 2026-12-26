"""CL1317. Reward-based pitch feedback with continuous actuator conditioning."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from .momentum_data import ROOT,DATA,slide

WEIGHTS = ROOT/'results.json'
CENTERS = np.arange(-6,11,2)
END = -7.


def changes(w,h,ratio,response,pos,speed):
    """One direct readout. Positions and velocities in encoder counts."""
    bell = np.exp(-.5*((h-CENTERS)/1.6)**2)
    axis = np.clip((response-.45)/.32,-1.5,1.5)
    basis = (w[:,:9]@bell)[:,None]
    modulation = (w[:,9:18]@bell)[:,None]
    body = (w[:,18:27]@bell)[:,None]
    common = basis+modulation*((ratio-.6)/.12)
    desired = (common+axis*body+w[:,27:28]*pos/24+w[:,28:29]*speed/8+
               w[:,29:30]*(pos-pos.mean(axis=1,keepdims=True))/12)
    return np.clip(np.floor(desired+.5),np.maximum(-8,speed-8),np.minimum(8,speed+8))


def commands(r,w,swap=False):
    origin = np.array(r['params'][111:114],int)
    tape = np.array(r['commands'][0])
    u = np.broadcast_to(tape,(len(w),*tape.shape)).copy()
    pos = np.zeros((len(w),3),int)
    v = pos.copy()
    response = np.array(r['response'])[[1,0,2] if swap else [0,1,2]]
    lo,hi = np.maximum(-34,-34-origin),np.minimum(34,34-origin)
    for i in range(r['length']):
        h = r['h']-i
        if h<END:
            break
        d = changes(w,h,r['ratio'],response,pos,v)
        y = np.clip(pos+d,lo,hi)
        u[:,i,1:4] = origin+y
        v,pos = y-pos,y
    u[:,i+1:,1:4] = origin+pos[:,None]
    if h<END:
        u[:,i,1:4] = origin+pos
    return u


def evaluate(test,r,u):
    out = test(r['params'],u)
    speed,rise,radius,time,_ = out[:,1:3,:].transpose(2,0,1)
    done = np.cumprod((speed>.05)&(rise>=.045),axis=1)
    progress = ((time>0)*(.24+.40*np.clip(rise/.065,0,1)+.19*np.clip(speed/.25,-.5,1)
                        -.16*radius/.076))
    origin = np.array(r['params'][111:114])
    d = np.diff(u[:,:,1:4],n=2,axis=1,prepend=np.broadcast_to(origin,(len(u),2,3)))
    rough = (d*d).mean(axis=(1,2))
    reward = done[:,0]+1.1*done[:,1]+progress[:,0]+.7*progress[:,1]-.016*rough
    return reward,done,rough


def fit(fold):
    start = process_time()
    data = json.loads(DATA.read_text())['rows']
    train = [r for r in data if 'params' in r and r['group']//2!=fold]
    rng = np.random.default_rng(131700+fold)
    # Initialize with smooth variation around a low-pass version of CL1295.
    policy = np.r_[[-3,2,5,-4,-7,-6,-2,5,6],np.zeros(18),-2,2,0]
    mean = policy.copy()
    noise = np.r_[np.full(9,4.),np.full(18,2.5),3.,2.,2.]
    top = -np.inf
    log = []
    with slide.fork.runtime() as test:
        for epoch in range(24):
            w = mean+noise*rng.normal(size=(96,len(mean)))
            w[0],w[1] = policy,mean
            reward,done,_ = map(np.array,zip(*(evaluate(test,r,commands(r,w)) for r in train)))
            # Penalize brittle solutions that sacrifice most of either room.
            groups = np.array([r['group'] for r in train])
            worst = np.minimum.reduce([reward[groups==g].mean(axis=0) for g in np.unique(groups)])
            score = .8*reward.mean(axis=0)+.2*worst
            best = np.argsort(-score,kind='stable')[:12]
            j = best[0]
            if score[j]>top:
                top,policy = float(score[j]),w[j].copy()
            mean = .25*mean+.75*w[best].mean(axis=0)
            noise = np.maximum(.20,.30*noise+.70*w[best].std(axis=0))
            log.append([top,*done[:,j].sum(axis=0).tolist()])
        tests = []
        for r in data:
            if r['group']//2!=fold or 'params' not in r:
                continue
            variants = np.concatenate([np.array(r['commands'][:1]),*[commands(r,policy[None],s) for s in (False,True)]])
            reward,done,rough = evaluate(test,r,variants)
            tests.append(dict(seed=r['seed'],paid=done.tolist(),rough=rough.tolist(),reward=reward.tolist()))
        print(fold,log[-1],flush=True)
    return dict(training=[r['seed'] for r in train],history=log,weights=policy.tolist(),
                tests=tests,cpu=process_time()-start)


def main():
    start = process_time()
    with ProcessPoolExecutor(2) as pool:
        folds = list(pool.map(fit,range(2)))
    tests = sum([f['tests'] for f in folds],[])
    paid = np.array([r['paid'] for r in tests]).sum(axis=0)
    rough = np.mean([r['rough'] for r in tests],axis=0)
    cpu = process_time()-start+sum(f['cpu'] for f in folds)
    print(paid,rough,cpu)
    files = {Path(__file__),DATA,*map(Path,json.loads(DATA.read_text())['pins'])}
    data = dict(folds=folds,paid=paid.tolist(),rough=rough.tolist(),cpu=cpu,pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    WEIGHTS.write_text(json.dumps(data,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
