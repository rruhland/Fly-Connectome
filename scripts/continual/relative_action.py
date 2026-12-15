"""CL069. Estimate a shared curve of reward vs motor offset across settings."""
from itertools import product
from pathlib import Path
from time import process_time
import numpy as np
from scipy.special import betaln, softmax

from . import paired_grip_score as p
from .paired_grip import v,_write,digest

ROOT = Path('artifacts/cl069_relative_action')
PLAN = ROOT/'PROTOCOL.md'
STEP = np.array([0,1,-1])
HYP = np.array(list(product(range(3),repeat=3)))
GAP = abs(STEP[HYP[:,:,None]]-STEP)
BINS = (GAP[...,None]==np.arange(3)).astype(float)
PRIOR = np.array([[1,2],[1,1],[2,1]]) # failures, wins
PANELS = ('later','rapid','first','fresh')
ROLES = ('shared','independent','local','pooled','stay','wins','mistakes','wrong')
SIZES = (12,30,87)


def posterior(counts):
    bins = np.einsum('hcad,cay->hdy',BINS,counts)+PRIOR
    logp = (betaln(bins[:,:,0],bins[:,:,1])-betaln(*PRIOR.T)).sum(1)
    weight = softmax(logp)
    rates = bins[:,:,1]/bins.sum(2)
    return np.einsum('h,hcad,hd->ca',weight,BINS,rates),weight


def group(area):
    mu = np.quantile(area,[1/6,.5,5/6])
    for _ in range(50):
        ids = np.argmin(abs(area[:,None]-mu),axis=1)
        new = np.array([area[ids==i].mean() for i in range(3)])
        if np.array_equal(mu,new):
            return ids
        mu = new
    raise ValueError('Nonconverged visual groups')


def query():
    rows = []
    for j in range(3):
        with np.load(v.ROOT/f'images-{j}.npz') as f:
            masks = np.unpackbits(f['masks'][:,0],axis=-1)
        rows.append([p.describe(masks[i]) for i in [*range(148,203),*range(61)]])
    table = np.stack(rows,axis=1)
    frames = []
    for path in (p.old.DATA,p.ROOT/'views-3.npz'):
        with np.load(path) as f:
            frames.append(np.stack([[p.describe(v.cap.red(im)) for im in row] for row in f['rgb']]))
    q = np.concatenate([table,*frames])
    assert q.shape==(127,3,8) and np.isfinite(q).all()
    return q


def schedule(seed):
    if seed is None:
        return np.tile(np.arange(87)%3,3)
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(3) for _ in range(87)])


def learn(ids,act,y):
    counts = np.zeros((3,3,2),int)
    np.add.at(counts,(ids,act,y.astype(int)),1)
    def mean(c):
        return (c[...,1]+1)/(c.sum(-1)+2)
    return dict(shared=posterior(counts)[0],independent=mean(counts),
                wins=posterior(counts*[0,1])[0],mistakes=posterior(counts*[1,0])[0],
                pooled=np.tile(mean(counts.sum(0)),(3,1)))


def choose(values,groups,local,act,y):
    out = {name:val.argmax(-1)[groups] for name,val in values.items()}
    out['stay'] = np.zeros_like(groups)
    out['wrong'] = np.roll(out['shared'],-1,axis=1)
    selected = act[local][...,None]==np.arange(3)
    out['local'] = ((1+(selected*y[local][...,None]).sum(-2))/(2+selected.sum(-2))).argmax(-1)
    return out


def score(action,win,stable):
    panels = {}
    for key,inputs,sel in (('later',slice(148,None),slice(55)),('rapid',slice(61),slice(55,116))):
        def chosen(y):
            return np.take_along_axis(y[inputs],action[sel,:,None],axis=2)[:,:,0]
        z,base = chosen(stable),stable[inputs,:,0]
        panels[key] = dict(legal=int(chosen(win).sum()),stable=int(z.sum()),
                          added=int((z&~base).sum()),lost=int((base&~z).sum()))
    for key,sel in [('first',slice(116,121)),('fresh',slice(121,127))]:
        z = action[sel]==np.arange(3)
        panels[key] = dict(correct=int(z.sum()),nominal=int(z[0].sum()),actions=action[sel].tolist())
    return panels


def summarize(rows):
    mean = {}
    for size in SIZES:
        mean[str(size)] = {role:{panel:{k:float(np.mean([r[str(size)][role][panel][k] for r in rows]))
                   for k in (('legal','stable','added','lost') if panel in PANELS[:2] else ('correct',))}
                   for panel in PANELS} for role in ROLES}
    return mean


def assess(base,mean):
    main = base['87']['shared']
    recognition = main['first']['correct']>=13 and main['first']['nominal']==3 and main['fresh']['correct']>=15
    def advantage(data,panel,role):
        return data['shared'][panel]['stable']-data[role][panel]['stable']
    table = [advantage(base['87'],k,'local') for k in PANELS[:2]]
    original = min(table)>=0 and max(table)>0 and all(advantage(base['87'],k,'stay')>0 for k in PANELS[:2])
    randomized = all(advantage(mean['30'],k,r)>0 and advantage(mean['87'],k,r)>=0
                     for k in PANELS[:2] for r in ('independent','local'))
    return dict(recognition=recognition,original=original,randomized=randomized,
                advance=recognition and original and randomized)


def report():
    win,stable,_ = v.e.src.load()
    x,y,orig,reward = p.practice()
    ids = group(x[:,0])
    q = query()
    dist = p.distance(x,y,q,p.metric(np.vstack((x,y))))
    groups = ids[dist.argmin(-1)]
    results = [{} for _ in range(25)]
    for size in SIZES:
        index = np.flatnonzero(np.arange(261)%87<size)
        local = np.argsort(dist[:,:,index],axis=-1,kind='stable')[:,:,:30]
        for row,seed in zip(results,[None,*range(31569000,31569024)],strict=True):
            act = schedule(seed)[index]
            awards = win[61+index%87,index//87,act]
            if seed is None:
                np.testing.assert_array_equal(act,orig[index])
                np.testing.assert_array_equal(awards,reward[index])
            values = learn(ids[index],act,awards)
            moves = choose(values,groups,local,act,awards)
            row[str(size)] = {role:score(moves[role],win,stable) for role in ROLES}
    mean = summarize(results[1:])
    files = [PLAN,Path(__file__),Path(p.__file__),p.ROOT/'results.json',v.e.src.ROOT/'results.json']
    return dict(criteria=assess(results[0],mean),original=results[0],mean=mean,randomized=results[1:],
                group_counts=np.bincount(ids).tolist(),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    r = report()
    _write(ROOT/'results.json',r)
    print(r['criteria'],r['group_counts'],process_time()-start)
    for name,d in [('original',r['original']['87']),*r['mean'].items()]:
        print(name)
        for role in ROLES:
            print(role,*[round(d[role][k][v],2) for k in PANELS for v in
                         (('legal','stable') if k in PANELS[:2] else ('correct',))])
