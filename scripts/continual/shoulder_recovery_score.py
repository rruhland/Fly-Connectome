"""CL187. Reconstruct shifted recovery and count displaced stock wins."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import shoulder_recovery as job
from .shoulder_recovery import ROOT,HARD,LEAD,trial,digest,_read,_write,rank,window


def load():
    files = {Path(__file__),Path(job.__file__)}
    shards = []
    cpu = 0.
    for slot in range(4):
        src = ROOT/f'trial-{slot}.npz'
        meta = src.with_suffix('.json')
        files.update([src,meta])
        m = _read(meta)
        assert all(digest(k)==v for k,v in m['pins'].items())
        cpu += m['cpu']
        with np.load(src) as f:
            assert (f['index']%4==slot).all()
            shards.append(dict(f))
    z = {k:np.concatenate([s[k] for s in shards]) for k in shards[0]}
    return z,cpu,files


def timing(p,k,lead,limits):
    """Last switch to match one reference, ignoring load. This does not guarantee arrival."""
    w = p['windows'][k]
    prior = p['windows'][k-1]
    start = p['credit'][k-1]['t']+1
    onset = w['t']
    cue = onset-lead
    ref = np.array(prior['ticks'][0]['ref'])
    step = limits[0,1]*.8
    stock = {}
    prepared = {}
    for j in range(prior['t'],onset):
        stock[j] = ref[1]
        if j==start:
            at = ref[1]
        if j>=start:
            prepared[j] = at
            at += np.clip(job.GOAL-at,-step,step)
        ref = np.clip(ref+limits[0]*p['actions'][j],*limits[1:])
    np.testing.assert_allclose(ref,w['ticks'][0]['ref'],rtol=0,atol=1e-9)
    def latest(path,end,target):
        return max(j for j in range(start,end) if abs(path[j]-target)<=step*(end-j)+1e-9)
    high = latest(stock,cue,prepared[cue])
    deep = latest(prepared,onset,ref[1])
    contact = p['placements']['delivered'][k]['far_contact']['time']*60
    return dict(credit_to_cue=cue-start,advance_high=cue-high,advance_deep=cue-deep,
                high_after_rival=high-contact,deep_after_rival=deep-contact)


def report():
    z,cpu,files = load()
    d,b,_,_,_=trial.archives()
    path = rank.ROOT/'responses.npz'
    files.add(path)
    with np.load(path) as f:
        r = dict(f)
    limits = r['limits']
    cases = {}
    for i,(idx,k,p) in enumerate(trial.cap.points(files)):
        depth = -p['placements']['delivered'][k]['near_bounce']['ball'][1]
        if i not in HARD and not (depth>=1.1 and d['outcome'][i,0].all()):
            continue
        match = np.flatnonzero(z['index']==i)
        j = match[0]
        lead = int(z['lead'][j])
        assert z['depth'][j]==depth and b['index'][i]==idx
        ix = np.flatnonzero((r['index']==i)&(r['role']==2))
        if not z['interrupted'][j]:
            ref = z['ref'][j]
            prefix = job.command(b['u'][i,0],z['original_ref'][j],ref,limits,lead)
            expected = prefix[None]
            if i in HARD:
                assert len(ix)==len(match)
                with patch.object(window,'LEAD',LEAD):
                    expected = np.concatenate([window.movement(ref,limits,prefix,r['target'][a:a+1],
                       r['rate'][a:a+1],0 if r['late'][a] else lead) for a in ix])
            np.testing.assert_array_equal(expected,z['u'][match])
        won = z['survived'][match]
        a = z['approach'][match]
        pre = z['pre'][match]
        n = a[:,:,7:10]*np.sign(a[:,:,8:9])
        speed = np.sum(pre[:,:,6:9]*n,axis=-1)
        hit = a[:,:,18]==1
        cases[str(i)] = dict(launch=int(d['launch'][i]),hard=i in HARD,n=len(match),lead=lead,
                timing=timing(p,k,lead,limits),depth=float(depth),steps=int(z['steps'][j]),interrupted=bool(z['interrupted'][j]),
                shoulder=[float(z['original_q'][j,1]),None if z['interrupted'][j] else float(z['q'][j,1])],
                contacts=hit.sum(0).tolist(),positive=((speed>0)&hit).sum(0).tolist(),
                forward=((z['exit'][match,:,3]>0)&hit).sum(0).tolist(),
                nominal=won[:,:,4].sum(0).tolist(),endpoints=won[:,:,[0,4,8]].all(2).sum(0).tolist(),
                stable=won.all(2).sum(0).tolist())
    assert sum(v['n'] for v in cases.values())==len(z['index'])
    def group(hard):
        g = [v for v in cases.values() if v['hard']==hard]
        fields = ('contacts','positive','forward','nominal','endpoints','stable')
        count = {k:np.array([r[k] for r in g]) for k in fields}
        return dict(n=len(g),trials=sum(v['n'] for v in g),interrupted=sum(v['interrupted'] for v in g),
             shoulder=np.median([v['shoulder'] for v in g if not v['interrupted']],axis=0).tolist(),
             moves={k:v.sum(0).tolist() for k,v in count.items()},
             coverage={k:(v>0).sum(0).tolist() for k,v in count.items()})
    hard,deep = group(True),group(False)
    saved = hard['coverage']['stable'][1]
    passes = saved>=2 and deep['coverage']['nominal'][1]>=.9*deep['n'] and deep['n']-deep['coverage']['endpoints'][1]<=saved
    return dict(cases=cases,hard=hard,deep=deep,passed=passes,cpu=cpu,calls=int(z['tested'].sum()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r=report()
    _write(ROOT/'results.json',r)
    print(r['hard'],r['deep'],r['cpu'],r['calls'])
