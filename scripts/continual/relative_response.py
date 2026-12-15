"""CL137. Write the selected action in the coordinate inferred from the wrist."""
from pathlib import Path
import sys
import numpy as np
from . import hidden_grip as prior
from .hidden_grip import g, s, acquire, TWIST, PANELS, _read, _write, digest

ROOT = Path('artifacts/cl137_relative_response')
PLAN = ROOT/'PROTOCOL.md'
MOVES = np.array(g.MOVES)
REVERSE = np.array([g.MOVES.index(-i) for i in MOVES])
ROLES = ('carry','frozen','cold','reset','legal','illegal','no_image','simple','exact','reversed')
N = len(ROLES)
NEUTRAL = int(np.flatnonzero(TWIST==0)[0])


def inputs():
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt1730_approach_history as opt
    d,visual,_,files = prior.inputs()
    practice,_,paths = s.load()
    files.update(paths)
    files.update([PLAN,Path(__file__)])
    with np.load(s.job.p.base.DATA) as f:
        x = g.design(np.stack([opt.flight(z) for z in f['onset']]))
    features = g.design(np.stack([opt.flight(z) for z in d['onset']]))
    plans = np.array(_read(s.ROOT/'results.json')['plans'])
    assert np.array_equal(d['valid'],np.ones_like(d['valid']))
    states = {}
    for n in (5,87):
        states[n] = [acquire.train(x,practice['sides'][:,0],g.PRACTICE[:n],p[:n],'all',np.arange(n)) for p in plans]
    return d,visual,features,states,files


def initial(models):
    a,b = [],[]
    for j in range(2):
        c = np.stack([m.a[j] for m in models])
        v = np.stack([m.b[j] for m in models])
        a.append(np.broadcast_to(c,(N,*c.shape)).copy())
        b.append(np.broadcast_to(v,(N,*v.shape)).copy())
        a[j][ROLES.index('cold')] = 4*np.eye(c.shape[-1])
        b[j][ROLES.index('cold')] = 0.
    return a,b


def select(state,x,offset,goal):
    """Choose among feasible relative increments. Offset is per role and input."""
    a,b = state
    predictions = []
    for k in range(2):
        coef = np.linalg.solve(a[k],b[k][...,None])[...,0]
        predictions.append(np.einsum('rpf,taf->rpta',coef,x[k]))
    reward = (.5+predictions[0]).clip(0.,1.)*(1.5+.5*goal*predictions[1].clip(-1.,1.))
    grid = offset[:,:,None]+MOVES
    idx = np.where(abs(grid[:,None])<=3,reward,-np.inf).argmax(-1)
    act = MOVES[idx]+offset[:,None]
    simple = ROLES.index('simple')
    act[simple] = np.clip(offset[simple]-goal,-3,3)
    return act+3,idx


def observe(state,x,index,goal,paid,target):
    assert not np.any(~paid&target)
    a,b = state
    take = np.ones_like(paid)
    take[[ROLES.index(r) for r in ('simple','frozen')]] = False
    take[ROLES.index('legal')] = paid[ROLES.index('legal')]
    take[ROLES.index('illegal')] = ~paid[ROLES.index('illegal')]
    use = index.copy()
    use[-1] = REVERSE[index[-1]]
    for k in range(2):
        labels = paid-.5 if k==0 else np.where(target,goal,-goal)
        mask = take if k==0 else take&paid
        v = x[k][use]*mask[...,None]
        a[k] += v[...,None]*v[...,None,:]
        b[k] += v*labels[...,None]


def offsets(image,exact):
    cue = np.broadcast_to(image,(N,len(image))).copy()
    cue[ROLES.index('no_image')] = 0
    cue[ROLES.index('exact')] = exact
    return cue


def play(models,x,offset,goals,reset,read,probe):
    source = initial(models)
    state = tuple([v.copy() for v in group] for group in source)
    j = ROLES.index('reset')
    actions = []
    before = probe(state)
    for t,goal in enumerate(goals):
        if reset[t]:
            for group,prior_group in zip(state,source):
                for v,v0 in zip(group,prior_group):
                    v[j] = v0[j]
        move,index = select(state,tuple(z[t:t+1] for z in x),offset[:,t:t+1],goal)
        action = move[:,:,0]
        paid,hit = read(t,action,goal)
        observe(state,tuple(z[t] for z in x),index[:,:,0],goal,paid,hit)
        actions.append(action)
    return np.stack(actions,-1),np.stack((before,probe(state)),axis=2)


def trial(d,visual,features,models,ids,other,twist,first,change):
    block,goals,slots = prior.schedule(d['launch'][ids],twist,first,change)
    offset = offsets(visual[slots,ids],TWIST[slots])
    neutral = offsets(visual[NEUTRAL,other],0)
    def read(t,act,goal):
        y = d['sides'][slots[t],ids[t],0,act]
        return y!=0,y==goal
    def probe(state):
        return select(state,tuple(v[other] for v in features),neutral,first)[0]
    acts,probes = play(models,tuple(v[ids] for v in features),offset,goals,
                       np.r_[False,np.diff(block)!=0],read,probe)
    return acts,probes,goals,slots,block
