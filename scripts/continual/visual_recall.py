"""CL061. Learn action payoffs indexed by wrist appearance, without session labels."""
from pathlib import Path
from time import process_time

import numpy as np
from . import recall_capture as cap, equipment_memory as e
from .live_score import _read,_write,digest

ROOT = cap.ROOT
ROLES = ('carry','frozen','reset','cold','pooled','raw','wins','faults','wrong','cycle',*e.FIXED)


def measure(packed):
    height,width = 288,384
    y,x = np.mgrid[:height,:width]
    f = cap.v.FOCAL
    weights = f/((x+.5-width/2)**2+(y+.5-height/2)**2+f*f)**1.5
    bits = np.unpackbits(packed,axis=-1)
    counts = bits.sum((-1,-2))
    area = np.einsum('...yx,yx->...',bits,weights)
    invalid = ((counts<250)|bits[...,0,:].any(-1)|bits[...,-1,:].any(-1)
               |bits[...,:,0].any(-1)|bits[...,:,-1].any(-1))
    features = np.log(np.maximum(np.stack([area,counts],axis=-1),1.e-12))
    features[invalid] = np.nan
    return features


def load():
    views,meta = [],[]
    for i in range(3):
        record = _read(ROOT/f'images-{i}.json')
        assert all(digest(k)==v for k,v in record['pins'].items())
        meta.append(record)
        with np.load(ROOT/f'images-{i}.npz') as f:
            masks = f['masks']
            for k,pair in zip((0,61,148),f['samples'],strict=True):
                assert cap.sha256(pair.tobytes()).hexdigest()==record['hashes'][k]
                np.testing.assert_array_equal(masks[k],np.packbits([cap.red(s) for s in pair],axis=-1))
            views.append(measure(masks))
    return np.stack(views,1),sum(v['cpu'] for v in meta)


def prior(x,y):
    obs = []
    for j in range(3):
        for i in range(len(x)):
            k = i%3
            obs.append([x[i,j],k,float(y[i,j,k])])
    return np.array(obs)


def estimate(experience,query):
    if not len(experience):
        return np.full(3,.5)
    x,a,y = experience.T
    weight = np.ones_like(y)
    if np.isfinite(query):
        weight = np.exp(-.5*((x-query)/.025)**2)
        weight[~np.isfinite(weight)] = 0.
    arm = a.astype(int)
    return (1+np.bincount(arm,weights=weight*y,minlength=3))/(2+np.bincount(arm,weights=weight,minlength=3))


def play(history,query,awards,launch,role):
    memory = np.empty((len(history)+len(launch),3))
    memory[:len(history)] = history
    count = 0 if role=='cold' else len(history)
    cursor = int(estimate(history,np.nan).argmax())
    choices = []
    for i,key in enumerate(launch):
        if role=='reset' and i and key!=launch[i-1]:
            count = len(history)
        x = query[i] if role!='pooled' else np.nan
        if role in e.FIXED:
            act = e.FIXED.index(role)
        elif role=='cycle':
            act = cursor
        else:
            act = int(estimate(memory[:count],x).argmax())
        choices.append(act)
        y = bool(awards[i,act])
        if not y:
            cursor = (cursor+1)%3
        if role=='frozen' or (role=='wins' and not y) or (role=='faults' and y):
            continue
        memory[count] = (x,act,y)
        count += 1
    return np.array(choices)


def evaluate(history,x,win,stable,launch,order):
    t = np.arange(len(launch))
    blocks = e.schedule(launch)
    setting = np.array([*order,order[0]])[blocks]
    early = np.zeros(len(t),bool)
    for b in range(3):
        early[np.flatnonzero(blocks==b)[:5]] = True
    selected = {}
    for role in ROLES:
        k = int(role=='raw')
        cue = x[t,(setting+int(role=='wrong'))%3,k]
        selected[role] = play(history[k],cue,win[t,setting],launch,role)
    rows = {}
    anchor = stable[t,setting,selected['stay']]
    for role,moves in selected.items():
        y,z = win[t,setting,moves],stable[t,setting,moves]
        rows[role] = dict(legal=int(y.sum()),stable=int(z.sum()),early=int(z[early].sum()),
                rest=int(z[~early].sum()),added=int((z&~anchor).sum()),lost=int((~z&anchor).sum()),
                revisit=int(z[blocks==2].sum()),original=int(z[setting==0].sum()),
                actions=moves.tolist(),paid=y.tolist(),paired=z.tolist())
    return dict(order=list(order),rows=rows)


def assess(totals):
    refs = ('cold','pooled','cycle',*e.FIXED)
    p,r = totals['primary'],totals['rapid']
    warm = all(p['carry']['stable']>=p[k]['stable']+6 and p['carry']['legal']>p[k]['legal']
               and r['carry']['stable']>r[k]['stable'] for k in refs)
    continuing = all(panel['carry']['stable']>panel[k]['stable']
                     and panel['carry']['original']>=panel['frozen']['original']
                     for panel in (p,r) for k in ('frozen','reset','wins','faults'))
    return dict(warm=warm,continuing=continuing)


def report():
    x,cpu = load()
    assert x.shape==(203,3,2,2)
    win,paired,_ = e.src.load()
    meta = e.base.ROOT/'cases.json'
    rows = _read(meta)['rows']
    history = [prior(x[61:148,:,0,k],win[61:148]) for k in range(2)]
    centers = np.nanmedian(x[61:148,:,0,:],axis=0)
    games,scores,criteria,quality = {},{},{},{}
    for j,name in enumerate(('ordinary','shift')):
        games[name],scores[name],quality[name] = {},{},{}
        for panel,ix in e.PARTS.items():
            launch = [r['launch'] for r in rows[ix]]
            views = x[ix,:,j,:]
            valid = np.isfinite(views[:,:,0])
            nearest = abs(views[:,:,None,:]-centers).argmin(2)
            correct = (nearest==np.arange(3)[None,:,None])&valid[:,:,None]
            quality[name][panel] = dict(valid=int(valid.sum()),n=valid.size,correct=correct.sum((0,1)).tolist())
            games[name][panel] = [evaluate(history,views,win[ix],paired[ix],launch,o)
                                  for o in e.permutations(range(3),2)]
            scores[name][panel] = {k:{n:sum(g['rows'][k][n] for g in games[name][panel])
                    for n in ('legal','stable','early','rest','added','lost','revisit','original')} for k in ROLES}
        criteria[name] = assess(scores[name])
    files = [cap.PLAN,meta,e.src.ROOT/'results.json',Path(__file__),Path(e.__file__)]
    files += [ROOT/f'images-{i}.json' for i in range(3)]
    return dict(criteria=criteria,quality=quality,totals=scores,games=games,capture_cpu=cpu,
         centers=np.exp(centers).tolist(),valid_prior=int(np.isfinite(history[0][:,0]).sum()),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],d['quality'],d['centers'],d['valid_prior'],d['capture_cpu'],process_time()-start)
    for role in ROLES:
        print(role,*[tuple(p[role].values()) for v in d['totals'].values() for p in v.values()])
