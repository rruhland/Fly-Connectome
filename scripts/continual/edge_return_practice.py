"""CL1992. Fast development calls with a delayed public pinhole observation."""
from dataclasses import dataclass
from time import process_time

import numpy as np

from . import edge_return as motor, edge_return_records as records
from . import ready_orientation_train as ready
from . import field_drops as d, field_court as c

prior = records.prior
ROOT = records.ROOT


def projected(a):
    def right(p):
        depth = .49-p[...,0]-.079*(p[...,2]-.152)
        return 565.*(p[...,1]+.043)/np.maximum(.025,depth)
    x = right(a[...,c.BALL])
    return np.stack([x,x-right(a[...,c.FACE])],axis=-1)


class Side(d.Side):
    """Absolute ball drift in the stationary view and offset from the blade."""
    def __init__(self, group, start, errors):
        super().__init__(group,start)
        self.horizontal = np.repeat(projected(start)[:,None,:],61,axis=1)
        self.errors = errors
        self.x,self.offset = np.rint(self.horizontal[:,0]).T*self.scale
        self.velocity = np.zeros(len(start))

    def read(self,t):
        duration = self.since+1
        gap,speed,on = super().read(t)
        good = self.since==0
        value = self.horizontal[self.lanes,60-self.delay]
        x,offset = np.rint(value.T+self.errors[:,t])*self.scale
        self.velocity = np.where(good,(x-self.x)*30/duration,self.velocity)
        self.x = np.where(good,x,self.x)
        self.offset = np.where(good,offset,self.offset)
        return gap,speed,on,self.offset,self.velocity,good

    def record(self,dense):
        super().record(dense)
        self.horizontal[:,:41] = self.horizontal[:,20:]
        self.horizontal[:,41:] = projected(dense[:,[0,1,2,3,*range(5,20),21]])


@dataclass(frozen=True)
class Pool:
    batch:d.Drops
    tilt:np.ndarray
    error:np.ndarray
    weights:np.ndarray
    label:np.ndarray
    state:np.ndarray

    def take(self,index):
        b = prior.p.old.take(self.batch,index)
        return Pool(b,self.tilt[index],self.error[index],self.weights[index],self.label[index],
                    self.state[index])


def pool(name,seed=199202,steps=44):
    rng = np.random.default_rng(seed)
    rows = records.load(name)
    batch = prior.p.offers(rows,seed+100,steps)
    state = prior.p.samples(rows,"carry")
    m = prior.player("curve")
    gains = m.prior + prior.p.learner.features(state)@m.gains
    n = len(rows)
    reps = len(batch.params)//n
    obs,_,present = ready.draw(rng,batch.params[::reps,108])
    bearing = np.where(present,obs,0.)
    errors = rng.normal(0.,.95,batch.errors.shape)
    index = np.arange(n*reps)//reps
    tags = np.array([row["index"] for row in rows])
    return Pool(batch,bearing[index],errors,gains[index],tags[index],state[index])


def play(data,kind,goal,cues="all",trace=False):
    n,steps = data.batch.errors.shape
    world = c.Court(data.batch.params)
    view = Side(data.batch,world.start,data.error)
    state = motor.Frame(n,kind,cues)
    sample = world.start
    ref = np.zeros((n,3))
    rate = ref.copy()
    prev_q = ref.copy()
    cmd = np.zeros((n,5))
    logs = []
    for t in range(steps):
        gap,speed,on,offset,vx,fresh = view.read(t)
        obs = state.read(data.tilt,offset,vx,on & fresh)
        q = np.rint(sample[:,2:5])
        target = goal(obs,gap,speed,ref,q,data.state)
        rate = state.rates(data.weights,ref,rate,q,q-prev_q,gap,speed,target,on)
        prev_q = q
        ref = ref+rate
        cmd[:,1:4] = ref
        dense = world.step(cmd,dense=True)
        view.record(dense)
        logs.append((dense,cmd.copy(),on.copy()))
        sample = dense[:,-1]
    dense,u,on = (np.stack(x,axis=1) for x in zip(*logs))
    return (dense,u,on) if trace else prior.p.grade(dense,u,on)


def simple(data,kind,coeff):
    action = lambda x,*args: (x@coeff)[:,None]*np.ones((1,3))
    return play(data,kind,action)


def sweep():
    start = process_time()
    data = pool("pilot")
    # One independent future release per pilot installation.
    data = data.take(np.arange(0,len(data.tilt),5))
    directions = np.array([[0,0,0],[-6,0,0],[-12,0,0],[-20,0,0],[-28,0,0],[12,0,0],
                           [0,0,-12],[0,-12,0],[-8,-5,-6],[-14,-8,-9]])
    grade = np.zeros((len(motor.TYPES),len(directions),len(data.tilt),4))
    for i,k in enumerate(motor.TYPES):
        for j,coeff in enumerate(directions):
            g = simple(data,k,coeff)
            grade[i,j] = g
            if j==0:
                np.testing.assert_array_equal(grade[0,0],g)
            count = g[:,0]
            print(k,coeff,int(count.sum()), [int((count>=v).sum()) for v in (1,2,3,4)],
                  int(count[data.label==0].sum()),round(process_time()-start,1),flush=True)
    return dict(grade=grade,directions=directions,kinds=np.array(motor.TYPES),label=data.label,
                cpu=process_time()-start)


if __name__=="__main__":
    result = sweep()
    with (ROOT/"sweep.npz").open("xb") as stream:
        np.savez_compressed(stream,**result)
