"""CL158. Learn exceptions to a fixed stroke by practicing one challenger at a time."""
from pathlib import Path
from time import process_time
import numpy as np
from . import cue_memory as agent, unseen_choices_score as source
from .unseen_choices_score import _read,_write,digest

ROOT = Path('artifacts/cl158_paired_practice')
ROLES = ('active','uniform','positive','negative','shuffle','reset','frozen','all','no_gain','no_loss')
STEPS = (0,8,24,48,103)
SEEDS = range(15800,15824)
RULE = agent.RULE


def kernel(forecasts):
    x = np.stack([agent.key(f) for f in forecasts])
    return np.exp(-.5*np.sum((x[:,None]-x[None])**2,axis=2))


def decide(value,count):
    pred = value/(1+count)
    return np.where(pred.max(-1)>.2,pred.argmax(-1),RULE)


def labels(d):
    return np.concatenate((d['outcome'],d['outcome'][np.arange(len(d['fixed'])),d['fixed']][:,None]),axis=1)


def schedule(w,y,seed,uniform=False):
    # Each row in 'chosen' is an actual practice action. No probe labels here.
    rng = np.random.default_rng(seed)
    n = len(y)
    chosen = np.zeros((n,RULE))
    reward = np.zeros_like(chosen)
    effects = np.zeros((3,4),int)
    for i in range(n):
        past = w[i,:i]
        visits = past@chosen[:i]
        score = past@reward[:i]/(1+visits)+1/np.sqrt(1+visits)
        a = rng.integers(RULE) if uniform else rng.choice(np.flatnonzero(score==score.max()))
        delta = int(y[i,a])-int(y[i,RULE])
        chosen[i,a],reward[i,a] = 1.,delta
        if i+1<n:
            # Both choices here are evaluation-only. No credit from them is stored.
            v = w[i+1,:i+1]
            u = decide(v[:-1]@reward[:i],v[:-1]@chosen[:i])
            b = decide(v@reward[:i+1],v@chosen[:i+1])
            net = int(y[i+1,b])-int(y[i+1,u])
            effects[delta+1] += [1,int(b!=u),int(net>0),int(net<0)]
    return chosen,reward,effects


def policy(role,k,chosen,reward,full,seed,boundary):
    def at(n):
        a,z = chosen[:n],reward[:n]
        w = k[:,:n]
        if role=='all':
            z = full[:n]
            a = np.ones_like(z)
        elif role=='shuffle':
            w = w[:,np.random.default_rng(seed+2000).permutation(n)]
        elif role=='reset' and n>boundary:
            w,a,z = w[:,boundary:],a[boundary:],z[boundary:]
        elif role=='frozen':
            w,a,z = w[:,:boundary],a[:boundary],z[:boundary]
        elif role in ('positive','negative','no_gain','no_loss'):
            mask = dict(positive=z>0,negative=z<0,no_gain=z<=0,no_loss=z>=0)[role]
            a,z = a*mask,z*mask
        return decide(w@z,w@a)
    return np.stack([at(n) for n in (*STEPS,boundary)])


def evaluate(a,y):
    win = y[np.arange(len(y)),a,0]
    stable = y[np.arange(len(y)),a].all(-1)
    baseline = y[:,-1,0]
    def avg(x):
        return x.sum(-1).mean(0).tolist()
    return dict(legal=avg(win[:,:-1]),stable=avg(stable[:,:-1]),first5=avg(win[:,:-1,:5]),
                gain=avg(win[:,-2]&~baseline),lost=avg(~win[:,-2]&baseline),
                boundary=avg(win[:,-1]),added=avg(win[:,-2]&~win[:,-1]),
                displaced=avg(~win[:,-2]&win[:,-1]),held=avg(win[:,-2]&win[:,-1]))


def run(train,test):
    x = np.concatenate((train['estimate'],test['estimate']))
    w = kernel(x)
    n = len(train['index'])
    y = labels(train)[:,:,0]
    full = y[:,:RULE].astype(int)-y[:,RULE,None]
    probe = labels(test)
    actions,steps,effects = [],[],[]
    for g in (0,1):
        idx = np.argsort(train['group']!=g,kind='stable')
        limit = int((train['group']==g).sum())
        inside = w[idx][:,idx]
        outside = w[n:,idx]
        for seed in SEEDS:
            active = schedule(inside,y[idx],seed)
            uniform = schedule(inside,y[idx],seed,True)
            steps.append([r[0].argmax(1) for r in (active,uniform)])
            effects.append([active[2],uniform[2]])
            scenarios = []
            for role in ROLES:
                m = uniform if role=='uniform' else active
                scenarios.append(policy(role,outside,m[0],m[1],full[idx],seed,limit))
            actions.append(scenarios)
    a = np.asarray(actions)
    assert (a[:,:,0]==RULE).all() and (a[:,ROLES.index('negative')]==RULE).all()
    summary = []
    for g in (0,1):
        ix = test['group']==g
        def rows(t):
            return {role:evaluate(t[:,j][:,:,ix],probe[ix]) for j,role in enumerate(ROLES)}
        summary.append(dict(pooled=rows(a),orders=[rows(t) for t in np.split(a,2)]))
    return summary,dict(actions=a,challenger=np.asarray(steps),effects=np.asarray(effects))


def report():
    start = process_time()
    path = source.ROOT/'results.json'
    assert all(digest(k)==v for k,v in _read(path)['pins'].items())
    train,test,_,_ = source.load()
    groups,records = run(train,test)
    target = ROOT/'actions.npz'
    np.savez_compressed(target,**records)
    files = [target,path,Path(__file__),Path(source.__file__),Path(agent.__file__),ROOT/'PROTOCOL.md']
    panels = [g['pooled'] for g in groups]
    def score(r):
        return r['legal'][-1]
    def check(r):
        return score(r)>=r['legal'][0]+1 and r['stable'][-1]>=r['stable'][0]
    passed = all(check(p['active']) for p in panels)
    extra = all(score(p['active'])>max(score(p[r]) for r in ('uniform','reset')) and
                score(p['active'])>=p['active']['boundary'] for p in panels)
    both = all(sum(score(p['active'])-score(p[r]) for p in panels)>0 for r in ('no_gain','no_loss'))
    return dict(panels=groups,roles=ROLES,steps=STEPS,passed=passed,active=passed and extra and both,
                both=both,next_effects=records['effects'].mean(0).tolist(),cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['active'],r['both'],r['cpu'],np.round(r['next_effects'],2))
    for g in r['panels']:
        for role,row in g['pooled'].items():
            print(role,np.round(row['legal'],2),np.round([row['stable'][-1],row['gain'],row['lost'],row['boundary']],2))
