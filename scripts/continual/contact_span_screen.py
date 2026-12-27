"""CL1675. Freeze visual evidence only. Generate each arm's full private history."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import motor_recourse_screen as old, gentle_film as film
from .contact_span import ROOT,FITS,prior,timing,src,train,motor,run,ref,law,fork

MODES = ('carrier','flex',*FITS,'fixed','reset','wrong')
STEPS = np.arange(-18,19,3)


def models(files):
    base = old.model(files)
    path = ROOT/'fit.json.gz'
    fits = json.loads(gzip.decompress(path.read_bytes()))
    assert src.pins(list(map(Path,fits['pins'])))==fits['pins']
    files.extend([path,Path(old.__file__),Path(prior.__file__),Path(timing.__file__)])
    result = dict(carrier=base,flex=base)
    for key,value in fits['fits'].items():
        result[key] = dict(base,**{k:np.array(v) for k,v in value.items()})
    for key in ('fixed','reset','wrong'):
        result[key] = result['span']
    return result


def swap(state):
    # Misassign the past shoulder and elbow observations at each boundary.
    # Apply the same permutation to the full covariance.
    order = np.r_[8:16,0:8,16:24]
    state[:24] = state[:24][order]
    p = state[24:].reshape(24,24)
    p[:] = p[np.ix_(order,order)]


def issue(play,fit,state,e,p):
    state[-3:-1] = run.start(2)
    if e['r']['offer']>0:
        swap(state[-1])
    pairs = []
    for name,m in zip(MODES,state,strict=True):
        body = m[:24].reshape(3,8)[:,:3].sum(1)
        pairs.append(old.choose(fit[name],*prior.cues(e,body),name))
    a,b = np.array(pairs).T
    x = prior.rates(e,fit['flex']['early'][a],fit['flex']['late'][b])
    u,q = play(p,e,x,state)
    u[-3:-2],q[-3:-2] = play(p,e,x[-3:-2],run.start(1),learning='fixed')
    if e['r']['offer']==0:
        np.testing.assert_array_equal(u[-2],u[3])
        np.testing.assert_array_equal(u[-1],u[3])
    if e['panel']=='gentle':
        np.testing.assert_array_equal(u[1],e['tape'])
    motor.check_commands(e,u)
    return u,q,pairs


def movement(e,q):
    # Pitch only. Count repeated measured direction switches at most three
    # reads apart; remove velocities with magnitude at most 3 deg/s.
    rapid = np.zeros(len(q),dtype=int)
    if e['frames']:
        v = np.diff(q[:,e['r']['start']-1:e['stop']],axis=1)*30.
        for i,u in enumerate(v):
            for axis in u.T:
                t = np.flatnonzero(abs(axis)>3.)
                turns = t[1:][np.diff(np.sign(axis[t]))!=0]
                rapid[i] += int(sum(np.diff(turns)<=3))
    return rapid.tolist()


def trial(play,sim,fit,hist,arm):
    state = run.start(len(MODES))
    for e in hist:
        r = e['r']
        p = e['p'][arm]
        u,q,pairs = issue(play,fit,state,e,p)
        steps = []
        for k in STEPS:
            y = sim(timing.desynchronize(p,k),u,e['setup'])
            steps.append(run.fit.prev.count(y,e['deadline']))
        scores = np.stack(steps,axis=-1)
        yield dict(seed=r['seed'],group=r['group'],panel=e['panel'],arm=arm,offer=r['offer'],
            level=p[109],pairs=pairs,scores=scores.tolist(),rapid=movement(e,q),
            different=(u!=u[1]).any(axis=(1,2)).tolist())


def summary(rows):
    n = np.asarray([r['scores'] for r in rows])
    out = {}
    for i,key in enumerate(MODES):
        y = n[:,i,:]
        v = y[:,6]
        d = v-n[:,1,6]
        out[key] = dict(hits=int(v.sum()),first=sum(int(v[j]) for j,r in enumerate(rows) if r['offer']==0),
            reached=[int((v>=k).sum()) for k in (1,2,3,4,8)],
            turns=sum(r['rapid'][i] for r in rows),
            curves=y.sum(0).tolist(),floor=[int(y[:,6-k:7+k].min(1).sum()) for k in range(7)],
            openings=[int((y[:,6-k:7+k].min(1)>0).sum()) for k in range(7)],
            rooms=[sum(int(v[j]) for j,r in enumerate(rows) if r['group']==g) for g in range(4)],
            changed=sum(r['different'][i] for r in rows),
            gain=int(d.clip(min=0).sum()),lost=int((-d).clip(min=0).sum()))
    return out


def main():
    files = [Path(__file__),*run.sources()]
    fit = models(files)
    groups = {}
    with run.runtime() as play,law.runtime(fork) as sim:
        groups['law'] = [r for hist in train.histories(files,True) for i in range(2)
                         for r in trial(play,sim,fit,hist,i)]
        groups['switch'] = [r for hist in old.switch(files) for r in trial(play,sim,fit,hist,0)]
        groups['gentle'] = [r for hist in film.histories(files) for r in trial(play,sim,fit,hist,0)]
    assert list(map(len,groups.values()))==[96,24,24]
    stats = {k:summary(v) for k,v in groups.items()}
    for k in ('constant','both'):
        stats[k] = summary([r for r in groups['law'] if r['panel']==k])
    for k,s in stats.items():
        print(k,{name:[a['hits'],a['floor'][4],a['turns']] for name,a in s.items()})
    with (ROOT/'screen.json').open('x') as f:
        json.dump(dict(groups=groups,stats=stats,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
