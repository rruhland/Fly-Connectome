"""CL1295. Fit continuous feedback weights from simulation rewards without derivatives."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import sliding_impact as fork

ROOT = Path('artifacts/cl1295_sliding_skill')
SOURCE = fork.ROOT/'results.json'
BANK = ROOT/'weights.json'


def mix(ratio):
    return np.clip((.64-ratio)/.06,0.,1.)


def features(h,ratio,u,v):
    return np.column_stack((np.ones(len(u)),np.full(len(u),np.tanh((h-4)/2)),
                            np.full(len(u),(h-4)/4),np.full(len(u),(ratio-.52)/.06),
                            u.mean(axis=1)/20,v.mean(axis=1)/8))


def velocity(w,x):
    return np.einsum('ni,nij->nj',x,w)


def objective(test,r,o,w):
    params = r['params']
    origin = np.array(params[110:115],int)
    tape = np.array(r['commands'][0])
    u = np.broadcast_to(tape,(len(w),*tape.shape)).copy()
    pos = np.zeros((len(w),3),int)
    v = pos.copy()
    alpha = mix(o['ratio'])
    lo,hi = np.maximum(-34,-34-origin[1:4]),np.minimum(34,34-origin[1:4])
    rough = np.zeros(len(w))
    for i in range(r['length']):
        h = 30*o['time']-(params[107]+15+i)
        if h<-.5:
            break
        x = features(h,o['ratio'],pos,v)
        desired = velocity(w,x)
        change = np.clip(np.floor(desired+.5).astype(int),np.maximum(-8,v-7),np.minimum(8,v+7))
        next_pos = np.clip(pos+change,lo,hi)
        actual = np.clip(tape[i,1:4]-origin[1:4],pos-8,pos+8)
        new = np.floor(actual+alpha*(next_pos-actual)+.5).astype(int)
        u[:,i,1:4] = origin[1:4]+new
        rough += np.square(new-pos-v).mean(axis=1)
        v,pos = new-pos,new
    # Keep position after the opening. Only the second impact is rewarded.
    if i < r['length'] and h<-.5:
        u[:,i:,1:4] = origin[1:4]+pos[:,None]
    else:
        u[:,r['length']:,1:4] = origin[1:4]+pos[:,None]
    out = test(params,u)
    speed,rise,radius,t,_ = out[:,1].T
    ok = (speed>.05)&(rise>=.045)
    quality = .65*np.clip(rise/.055,0,1)+.24*np.clip(speed/.3,-.25,1)-.13*radius/.076
    return .38*ok+(t>0)*(.21+quality)-.0008*rough,ok


def train(fold):
    start = process_time()
    rows = json.loads(SOURCE.read_text())['rows']
    openings = {r['seed']:next((t['opening'] for t in r['trace'] if t['started']),None)
                for g in range(4) if g//2!=fold for r in fork.sim.base.sim.play.read(fork.run.path(g))
                if r['role']=='online' and r['level'] is not None}
    fit = [(r,openings[r['seed']]) for r in rows if r['seed'] in openings
           and openings[r['seed']] and mix(openings[r['seed']]['ratio'])>0]
    rng = np.random.default_rng(1295000+fold)
    # Correlated exploration for pitch. Arms and joints may also differ.
    mean = np.zeros((6,3))
    sd = np.full((6,3),4.)
    best,top = None,-np.inf
    history = []
    with fork.runtime() as test:
        for epoch in range(26):
            w = mean+sd*(.8*rng.normal(size=(144,6,1))+.6*rng.normal(size=(144,6,3)))
            w[0] = mean if best is None else best
            score,ok = map(np.array,zip(*(objective(test,r,o,w) for r,o in fit)))
            y = score.mean(axis=0)
            elite = np.argsort(-y,kind='stable')[:18]
            j = elite[0]
            if y[j]>top:
                top,best = float(y[j]),w[j].copy()
            mean = .2*mean+.8*w[elite].mean(axis=0)
            sd = np.maximum(.22,.35*sd+.65*w[elite].std(axis=0))
            history.append([float(y[j]),int(ok[:,j].sum())])
    return dict(w=best.tolist(),training=[r['seed'] for r,_ in fit],history=history),process_time()-start


def main():
    with ProcessPoolExecutor(2) as pool:
        data,cpu = zip(*pool.map(train,range(2)))
    files = [SOURCE,Path(__file__),ROOT/'PROTOCOL.md']
    d = dict(folds=data,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                               for p in files},cpu=sum(cpu))
    BANK.write_text(json.dumps(d,allow_nan=False)+'\n')
    print([(len(f['training']),f['history'][-1]) for f in data],sum(cpu))


if __name__=='__main__':
    main()
