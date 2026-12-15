"""CL132. Infer a shift in the effect of commanded roll from a chosen outcome."""
from pathlib import Path
import sys
import numpy as np
from . import grip_goals_score as src, goal_acquisition as acquire
from .grip_goals_score import ACTIONS,TWIST,PANELS,_read,_write,digest

ROOT = Path('artifacts/cl132_hidden_grip')
PLAN = ROOT/'PROTOCOL.md'
g,s = acquire.g,acquire.s
MOVES = np.array([*g.MOVES,-3,3])
EFFECT = MOVES[:,None]-ACTIONS
FILTERS = ('carry','legal','illegal','binary','last','reset','cold_filter')
FIXED = ('ordinary','frozen','cold','uniform','visual','exact','last_side')
ROLES = FILTERS+FIXED


def responses(legal,side):
    # Arrays have shape (practice schedules, arrivals, chosen action, possible shift).
    # Smooth three outcomes symmetrically. The third component is implicit for scoring.
    return .9*legal+2/30, .9*legal*side


def models(d,files):
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt1730_approach_history as opt
    practice,_,pins = s.load()
    files.update(pins)
    plan = s.ROOT/'results.json'
    assert all(digest(k)==h for k,h in _read(plan)['pins'].items())
    paths = g.source.job.p.base
    files.update([paths.DATA,plan,Path(opt.__file__),Path(g.__file__),Path(s.__file__),Path(acquire.__file__)])
    with np.load(paths.DATA) as f:
        x = g.design(np.stack([opt.flight(v) for v in f['onset']]))
    assert set(practice['launch'][g.PRACTICE]).isdisjoint(d['launch'])
    brains = [acquire.train(x,practice['sides'][:,0],g.PRACTICE,np.array(p),'all',np.arange(87))
              for p in _read(plan)['plans']]
    trial = g.design(np.stack([opt.flight(v) for v in d['onset']]))
    scores = []
    for j,fields in enumerate(trial):
        coef = np.stack([np.linalg.solve(m.a[j],m.b[j]) for m in brains])
        scores.append(np.einsum('nf,taf->nta',coef,fields))
    idx = (EFFECT.clip(-2,2)[...,None]==np.array(g.MOVES)).argmax(-1)
    legal = np.clip(.5+scores[0],0.,1.)[:,:,idx]*(.5**np.maximum(abs(EFFECT)-2,0))
    side = np.clip(scores[1],-1.,1.)[:,:,idx]
    cold = responses(np.broadcast_to(.6*.5**abs(EFFECT),legal.shape),-EFFECT.clip(-1,1))
    return responses(legal,side),cold


def choose(legal,signed,probability,goal):
    value = 1.5*legal+.5*goal*signed
    return np.argmax(np.einsum('naj,nj->na',value,probability),axis=1)


def update(role,prior,legal,signed,action,goal,paid,target):
    """The actual outcome is reconstructed only from two public scoreboard bits."""
    r = np.arange(len(action))
    p,q = legal[r,action],signed[r,action]
    evidence = p if role=='binary' else .5*(p+goal*np.where(target,1.,-1.)[:,None]*q)
    like = np.where(paid[:,None],evidence,1.-p)
    if role in ('legal','illegal'):
        like[paid!=(role=='legal')] = 1.
    posterior = like if role=='last' else prior*like
    return .95*posterior/posterior.sum(1,keepdims=True)+.05/7


def process(role,model,ids,goals,read,cue=None,boundaries=None):
    assert (cue is not None)==(role in ('exact','visual'))
    assert (boundaries is not None)==(role=='reset')
    n = len(model[0])
    uniform = np.full((n,7),1./7)
    point = np.eye(7)
    prob = uniform.copy()
    actions = np.empty((n,len(ids)),int)
    for t,(i,goal) in enumerate(zip(ids,goals,strict=True)):
        legal,signed = model[0][:,i],model[1][:,i]
        if role=='reset' and boundaries[t]:
            prob = uniform.copy()
        if cue is not None:
            prob[:] = point[cue[t]+3]
        elif role in ('frozen','cold') or role=='last_side' and not t:
            prob[:] = point[3]
        a = np.zeros(n,int) if role=='ordinary' else choose(legal,signed,prob,goal)
        actions[:,t] = MOVES[a]+3
        if role in FILTERS or role=='last_side':
            paid,target = read(t,actions[:,t],goal)
            if role=='last_side':
                offset = (MOVES[a]+np.where(target,goal,-goal)).clip(-3,3)
                prob[paid] = point[offset[paid]+3]
            else:
                prob = update(role,prob,legal,signed,a,goal,paid,target)
    return actions


def schedule(launch,twist,initial,change):
    block = s.schedule(launch)
    sign = np.where(block==1,-1,1)
    physical = twist*sign
    goals = initial*(sign if change else np.ones_like(sign))
    slots = (physical[:,None]==TWIST).argmax(1)
    np.testing.assert_array_equal(TWIST[slots],physical)
    return block,goals,slots


def simulate(d,visual,models,ids,twist,initial,change):
    block,goals,slots = schedule(d['launch'][ids],twist,initial,change)
    labels = d['sides'][slots,ids]
    def read(t,a,goal):
        y = labels[t,0,a]
        return y!=0,y==goal
    rows = []
    for role in ROLES:
        model = models[int(role in ('cold','cold_filter'))]
        cue = TWIST[slots] if role=='exact' else visual[slots,ids] if role=='visual' else None
        reset = np.r_[True,np.diff(block)!=0] if role=='reset' else None
        rows.append(process(role,model,ids,goals,read,cue,reset))
    return np.stack(rows),block,goals,slots


def inputs():
    d,_,files = src.load()
    files.update([Path(src.__file__),Path(__file__),PLAN])
    check = src.job.old.ROOT/'results.json'
    files.add(check)
    meta = _read(check)
    assert all(digest(k)==h for k,h in meta['pins'].items())
    np.testing.assert_array_equal(meta['launch'],d['launch'])
    return d,np.array(meta['scaled']),models(d,files),files
