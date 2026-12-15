"""CL040. Compare reference and motion at an identical pre-impact tick."""
import json
from pathlib import Path
import numpy as np
from .authority import ROOT, DATA, pitch, read, digest


def sample(d):
    ticks = np.minimum(30,np.floor(d['eta']).astype(int)-2)
    assert (ticks>=1).all()
    q,r = [d[k][np.arange(len(ticks)),:,ticks-1] for k in ('encoder','reference')]
    a = d['approach']
    visible = np.isfinite(q).all(2)&np.isfinite(r).all(2)
    eligible = visible&((a[:,:,18]==0)|(a[:,:,0]*60>ticks[:,None]+1.e-8))
    return ticks,q,r,eligible.all(1)


def report():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    meta = read(ROOT/'cases.json')
    assert all(digest(f)==h for f,h in meta['pins'].items())
    with np.load(DATA) as receipt,np.load(pitch.ROOT/'trial.npz') as prior:
        d = dict(receipt)
        for k in ['win','stress']:
            np.testing.assert_array_equal(d[k][:,:2],prior[k][:,[0,3]])
        np.testing.assert_array_equal(d['index'],prior['index'])
        covered = prior['stress'][:,:9].all(2).any(1)
    ticks,q,r,ok = sample(d)
    ids = d['index']
    arm = Arm()
    rapid = ids<61
    hit = d['approach'][:,0,18]>0
    def metric(x,mask):
        z = x[mask]
        change = np.median(z[:,1:,1:4]-z[:,:1,1:4],axis=0)
        height = arm.pose(z.reshape(-1,5))[:,2].reshape(-1,3)
        gain = 1000*(height[:,1:]-height[:,:1])
        return dict(angles=change.tolist(),mm=np.median(gain,axis=0).tolist(),
                    positive=(gain>0).sum(0).tolist())
    groups = {}
    outcomes = {}
    for name,grp in [('rapid',rapid),('practice',~rapid)]:
        for label,subset in [('hit',hit),('miss',~hit)]:
            mask = grp&subset&ok
            groups[name+'_'+label] = dict(n=int(mask.sum()),missing=ids[grp&subset&~ok].tolist(),
                           intended=np.median(d['delta'][mask,1:,1:4],axis=0).tolist(),
                           reference=metric(r,mask),encoder=metric(q,mask))
        win = d['win']
        paired = d['stress'].all(2)
        assert not (paired&~win).any()
        outcomes[name] = dict(legal=win[grp].sum(0).tolist(),paired=paired[grp].sum(0).tolist(),
                  added=ids[grp&paired[:,2]&~paired[:,0]].tolist(),
                  lost=ids[grp&paired[:,0]&~paired[:,2]].tolist(),
                  beyond=ids[grp&paired[:,2]&~covered].tolist())
    test = groups['rapid_miss']
    shoulder,elbow = test['encoder']['mm']
    return dict(groups=groups,outcomes=outcomes,discrepancy=test['n']>=10 and shoulder<15.,
                advance=test['n']>=10 and elbow-shoulder>=25. and len(outcomes['rapid']['beyond'])>=3,
                cpu=meta['cpu'],trials=int(d['win'].size+2*d['win'][:,2].sum()),
                scoring=digest(Path(__file__)))


if __name__=='__main__':
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['cpu'],out['trials'],out['discrepancy'],out['advance'],out['outcomes'])
    for name,g in out['groups'].items():
        print(name,g['n'],g['missing'],'goal',np.round(g['intended'],3))
        for k in ['reference','encoder']:
            print(k,np.round(g[k]['angles'],3),np.round(g[k]['mm'],1),g[k]['positive'])
