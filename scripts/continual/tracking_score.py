"""Replay update decisions and compare single-attempt tracking outcomes."""
import json
import numpy as np
from .tracking import ROOT,DATA,ROLES,read,digest,u,update


def audit(d,w):
    state = np.zeros((len(ROLES),5))
    for i,target in enumerate(w):
        if i and d['train'][i-1] and not d['train'][i]:
            state[ROLES.index('reset')] = 0
        np.testing.assert_array_equal(state,d['before'][i])
        q,t = target[7:12],target[0]*60
        k = int(np.floor(t-1))
        assert k==d['k'][i]
        error = q+(k-t)*d['rate'][i]-d['encoder'][i]
        np.testing.assert_array_equal(error,d['error'][i])
        update(state,q,error,d['win'][i],d['train'][i])


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as pack,np.load(u.DATA) as source,np.load(u.phase.DATA) as prior:
        d = dict(pack)
        valid = source['check'][:,1,0]>=-.003
        ids = source['index']
        w = source['windows'][valid,1,3]
        np.testing.assert_array_equal(d['index'],ids[valid])
        stable = prior['stress'][ids,1,0].all(1)
    audit(d,w)
    train = ids<25
    np.testing.assert_array_equal(d['train'],train[valid])
    assert len(ids)==27 and valid.sum()==25 and train.sum()==11
    a,m,y = d['approach'],d['motion'],d['win']
    paired = d['stress'].all(2)
    hit = a[...,18]>0
    assert not (y&~hit).any() and not (paired&~y).any()
    n = a[...,7:10]*np.sign(a[...,8:9])
    off = m[...,:3]-a[...,4:7]
    face = hit & (np.linalg.norm(np.cross(off,n),axis=-1)<=.076) & ((off*n).sum(-1)>0)
    err = np.linalg.norm(d['error'],axis=-1)
    common = np.isfinite(err).all(1)
    speed = (n*m[...,6:9]).sum(-1)
    normal = np.rad2deg(np.arccos(np.clip((n*w[:,None,15:18]).sum(-1),-1.,1.)))
    stats = {}
    for label,mask in [('early',train),('later',~train),('all',ids>=0)]:
        rows = {}
        idx = mask[valid]
        for j,role in enumerate(ROLES):
            now = np.zeros_like(stable)
            now[valid] = paired[:,j]
            matched = idx&hit[:,j]
            def median(v):
                return float(np.median(v[matched])) if matched.any() else None
            rows[role] = dict(legal=int(y[idx,j].sum()),paired=int(now[mask].sum()),
                              hits=int(matched.sum()),faces=int(face[idx,j].sum()),
                              gained=ids[mask&now&~stable].tolist(),lost=ids[mask&~now&stable].tolist(),
                              tracking=float(np.median(err[idx&common,j])),
                              normal_deg=median(normal[:,j]),speed=median(speed[:,j]),
                              normal_speed_delta=median(speed[:,j]-w[:,19]),
                              height_delta_mm=median((a[:,j,6]-w[:,14])*1000))
        stats[label] = rows
    h = stats['later']
    k = h['carry']
    learning = (k['tracking']<=.8*h['plain']['tracking'] and k['paired']>=2+h['plain']['paired']
              and all(k['paired']>h[r]['paired'] for r in ('wins','faults'))
              and all(k['paired']>=h[r]['paired'] for r in ('frozen','reset')))
    moves = [r for r in ('plain','ramp','carry') if len(stats['all'][r]['gained'])>=4
             and len(h[r]['gained'])>=2]
    return dict(stats=stats,learning=learning,moves=moves,common=int(common.sum()),cpu=meta['cpu'],
                trials=int(y.size*2+2*y.sum()))


if __name__=='__main__':
    out = report()
    print(out['learning'],out['moves'],out['common'],out['cpu'],out['trials'])
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for role in ROLES:
        print(role,[(k,r[role]['legal'],r[role]['paired'],round(r[role]['tracking'],3))
                    for k,r in out['stats'].items()])
    for role in ('plain','ramp','carry'):
        print(role,out['stats']['all'][role])
