"""CL1438. Learn the direct readout after a second forecast is due."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import gradual_drive as previous

ROOT = Path('artifacts/cl1438_renew_lift')
MODEL = ROOT/'fit.json'
POLICY = json.loads(previous.MODEL.read_text())
fork = previous.fork
WIDTH = 24
CLOCK = 60/9.81


def period(speed):
    return float(np.clip(speed*CLOCK,3.,12.))


def renewal(w,h,p,body,u,v):
    """Relative motion and public flight features only. One command per joint."""
    # Scale the temporal basis to the duration, retaining information about
    # actual time and the sign of the timing residual.
    x = np.exp(-.5*((h/p-np.linspace(-.25,1.,7))/.17)**2)
    a = np.clip((body-.45)/.32,-1.5,1.5)
    z = (w[:,:7]@x+(p-8.)/3.*(w[:,7:14]@x))[:,None]
    z = z+(w[:,14:21]@x)[:,None]*a
    mean = u.mean(axis=1,keepdims=True)
    y = z+w[:,21:22]*mean/18+w[:,22:23]*(u-mean)/12+w[:,23:24]*v/8
    return np.clip(np.floor(y+.5),np.maximum(-8,v-4),np.minimum(8,v+4))


def apply(w,commands,start,o,body,until,clock):
    tape = np.broadcast_to(commands,(len(w),*commands.shape)).astype(float,copy=True)
    if start>=until:
        return tape
    assert start>=2
    u = tape[:,start-1,1:4]-o
    v = tape[:,start-1,1:4]-tape[:,start-2,1:4]
    low,high = np.maximum(-34,-34-o),np.minimum(34,34-o)
    for j in range(start,until):
        h,p = clock(j)
        d = renewal(w,h,p,body,u,v)
        y = np.clip(u+d,low,high)
        tape[:,j,1:4] = y+o
        u,v = y,y-u
    tape[:,until:,1:4] = (o+u)[:,None]
    return tape


def practice(test,r,rng):
    sample = previous.sample(r,rng)
    if not sample:
        return
    row,tape,start,strength = sample
    q = row['params'].copy()
    # Redraw material and move the synthetic first revision accordingly.
    level = rng.uniform(.555,.87)
    j,t,ratio = row['update']
    moved = np.clip(ratio+level-q[109],.46,.92)
    q[109] = level
    row = dict(row,params=q,update=(j,t+CLOCK*row['incoming']*(moved-ratio),moved),
               length=min(len(tape),int(rng.integers(32,48))))
    first = previous.timing.play(row)
    trigger = previous.fit.prepare(row,first)
    if not trigger:
        return
    old = previous.drive(np.array([POLICY['w']]),row,first,trigger)[0]
    hit = test(q,previous.PRESSURE.internal(old[None],q[111],strength))[0]
    if hit[2,3]<=0:
        return
    # Assisted practice. Corrupt the observed incoming speed and arrival.
    # Keep missed powered hits in the data if the ball still came back.
    p = period((hit[2,3]-hit[1,3])*9.81/2+rng.normal(0,.065))
    arrival = hit[2,3]*30-q[107]+rng.normal(-.12,.42)
    cut = max(trigger[0]+1,int(np.ceil(arrival)))
    if cut>=row['length']:
        return
    return row,old,strength,cut,arrival+p,p


def evaluate(test,w,cases):
    total = np.zeros(len(w)+1)
    counts = np.zeros((len(w)+1,4),int)
    trace = np.zeros((len(w)+1,3))
    for r,old,strength,cut,at,p in cases:
        q = r['params']
        new = apply(w,old,cut,q[111:114],r['response'],r['length'],lambda j:(at-j,p))
        tape = np.concatenate((old[None],new))
        v,z,x,t,_ = test(q,previous.PRESSURE.internal(tape,q[111],strength))[:,1:5].transpose(2,0,1)
        win = np.cumprod((v>.05)&(z>=.045),axis=1)
        reward = (t>0)*(.18+np.clip(z/.065,0,1.45)+.55*np.clip(v/.16,-.7,1)-.19*x/.076)
        cost = previous.model.costs(tape,(r,q))
        total += win@[1,2,4,2]+reward[:,2]*(.23+.83*win[:,1])+.25*reward[:,3]
        total -= cost@[.045,.005,.016]
        counts += win
        trace += cost
    return total/len(cases),counts,trace/len(cases)


def train():
    t0 = process_time()
    rng = np.random.default_rng(143800)
    rows = previous.model.motor.practice()
    center = np.r_[np.zeros(21),-2.,-1.,3.]
    best = center
    scale = np.r_[np.full(7,4.),np.full(14,1.6),1.3,.9,1.3]
    bank = [center]
    with fork.runtime() as test:
        def generate(n):
            return [c for _ in range(n) for r in rows if (c:=practice(test,r,rng)) is not None]
        data = generate(8)
        print('practice',len(data),process_time()-t0,flush=True)
        for k in range(42):
            batch = [data[i] for i in rng.choice(len(data),24,replace=False)]
            candidates = center+scale*rng.normal(size=(72,WIDTH))
            candidates[0],candidates[1] = center,best
            y,_,_ = evaluate(test,candidates,batch)
            elite = candidates[np.argsort(-y[1:],kind='stable')[:9]]
            best = elite[0]
            center = .25*center+.75*elite.mean(0)
            scale = np.maximum(.11,.50*scale+.50*elite.std(axis=0))
            bank.extend([center,best])
        rng = np.random.default_rng(143801)
        validation = generate(4)
        y,n,cost = evaluate(test,np.array(bank),validation)
    j = int(np.argmax(y[1:]))+1
    source = previous.MODEL
    files = {source,Path(previous.__file__),Path(__file__),ROOT/'PROTOCOL.md',*map(Path,POLICY['pins'])}
    result = dict(w=bank[j-1].tolist(),n=len(data),training=[r['seed'] for r in rows],validation=len(validation),
                  counts=n[[0,j]].tolist(),scores=y[[0,j]].tolist(),cost=cost[[0,j]].tolist(),
                  index=j,cpu=process_time()-t0,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['counts'],result['scores'],result['cost'],result['cpu'])


if __name__=='__main__':
    train()
