"""Single-outcome, per-joint tracking memory evaluated with CL034 practice."""
import json
from pathlib import Path

import numpy as np

from .redundancy import ROOT,DATA,t,digest,read,cost

ROLES = ('carry','wins','faults','reset','frozen','geometry','simple','latest')


def features(initial,targets,rate):
    travel = targets[:,7:12]-initial
    velocity = travel/targets[:,:1]
    total = np.broadcast_to(np.abs(travel).sum(1,keepdims=True),travel.shape)
    return np.stack([np.ones_like(travel),np.abs(travel),np.maximum(velocity,0.),
                     np.maximum(-velocity,0.),np.abs(rate)*60,
                     np.maximum(abs(velocity)-1.,0.),total],axis=-1)


class Tracker:
    def __init__(self,role):
        self.role = role
        self.A = np.tile(np.eye(7),(5,1,1))
        self.b = np.zeros((5,7,1))

    def choose(self,initial,targets,rate):
        if self.role=='latest':
            return 0
        x = features(initial,targets,rate)
        value = .025*cost(targets)
        if self.role=='simple':
            value += np.max(x[:,:,2:4],axis=(1,2))
        elif self.role!='geometry':
            w = np.linalg.solve(self.A,self.b)[:,:,0]
            forecast = np.maximum(np.sum(x*w,axis=-1),0.)
            value += np.linalg.norm(forecast,axis=1)
        return int(np.argmin(value))

    def update(self,initial,target,rate,error,win,early):
        if self.role in ('latest','geometry','simple') or self.role=='frozen' and not early:
            return
        if self.role=='wins' and not win or self.role=='faults' and win:
            return
        if np.isfinite(error).all():
            x = features(initial[None],target[None],rate[None])[0]
            self.A += x[:,:,None]*x[:,None,:]
            self.b += (x*abs(error)[:,None])[:,:,None]


def actions(d,role):
    indices = []
    bank = Tracker(role)
    after = False
    for i in np.unique(d['index']):
        if i>=25 and not after:
            after = True
            if role=='reset':
                bank = Tracker(role)
        group = np.flatnonzero(d['index']==i)
        j = group[bank.choose(d['initial'][group],d['target'][group],d['rate'][group])]
        indices.append(int(j))
        bank.update(d['initial'][j],d['target'][j],d['rate'][j],d['error'][j],bool(d['win'][j]),i<25)
    return indices


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(f)==h for f,h in meta['pins'].items())
    with np.load(DATA) as f,np.load(t.u.DATA) as u,np.load(t.u.phase.DATA) as p:
        d,ids = dict(f),u['index']
        keep = u['check'][:,1,0]>=-.003
        old = p['stress'][ids,1,0].all(1)
        np.testing.assert_array_equal(np.unique(d['index']),ids[keep])
    assert not (d['stress']&~d['win'][:,None]).any()
    selected = {role:actions(d,role) for role in ROLES}
    errors = np.linalg.norm(d['error'],axis=1)
    common = np.isfinite(errors[np.array(list(selected.values()))]).all(0)
    paired = d['stress'].all(1)
    stats = {}
    for label,mask in [('early',ids<25),('later',ids>=25),('all',ids>=0)]:
        stats[label] = {}
        for role in (*ROLES,'any'):
            y,stable = np.zeros_like(old),np.zeros_like(old)
            if role=='any':
                y = np.isin(ids,d['index'][d['win']])
                stable = np.isin(ids,d['index'][paired])
                err = None
            else:
                ii = selected[role]
                y[keep],stable[keep] = d['win'][ii],paired[ii]
                err = float(np.median(errors[ii][mask[keep]&common]))
            stats[label][role] = dict(legal=int(y[mask].sum()),paired=int(stable[mask].sum()),
                gained=ids[mask&~old&stable].tolist(),lost=ids[mask&old&~stable].tolist(),error=err)
    h = stats['later']
    win = h['carry']['paired']
    learn = (h['carry']['error']<=.8*h['geometry']['error'] and
             all(win>=h[r]['paired']+2 for r in ('geometry','simple')) and
             all(win>h[r]['paired'] for r in ('wins','faults')) and
             all(win>=h[r]['paired'] for r in ('reset','frozen')))
    promote = [r for r in ROLES if len(stats['all'][r]['gained'])>=4 and len(h[r]['gained'])>=2
               and stats['all'][r]['paired']>=int(old.sum())]
    return dict(stats=stats,selected=selected,learning=learn,promote=promote,
                stop=len(stats['all']['any']['gained'])<4,common=int(common.sum()),
                trials=int(len(paired)+2*d['win'].sum()),cpu=meta['cpu'],script=digest(Path(__file__)))


if __name__=='__main__':
    out = report()
    print(out['learning'],out['promote'],out['stop'],out['common'],out['trials'],out['cpu'])
    for role in (*ROLES,'any'):
        print(role,[(p[role]['legal'],p[role]['paired'],round(p[role]['error'] or 0,3)) for p in out['stats'].values()],
              out['stats']['all'][role]['gained'],out['stats']['all'][role]['lost'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
