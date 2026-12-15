"""CL108. Compare paired body and camera-key interventions and timing warnings."""
from pathlib import Path
import numpy as np
from . import body_key as job,central_recovery_score as center
from .body_key import ROOT,_read,_write,digest


def check_teacher(files):
    d,_,refs = center.base.load()
    central,_,more = center.base.load(center.ROOT)
    files.update([*refs,*more])
    keep = d['role']==2
    target = d['target'][keep]
    with np.load(ROOT/'cuts-0-0.npz') as f:
        delay = job.delay(central['ref'],f['limits'],target[:,7:12],d['rate'][keep],60*target[:,0]+12,6.,2.)
    speed = center.speed.motion(central)
    mask = speed['face']&(d['depth'][keep]<1.10)
    def pair(take):
        return [int((take&(speed['speed']<=0)).sum()),int(take.sum())]
    return dict(late=pair(mask&(delay>=1)),other=pair(mask&(delay<1)))


def score(d):
    n = len(d['key'])//4
    assert n==13
    np.testing.assert_array_equal(d['key'],np.tile([0,1,0,1],n))
    np.testing.assert_array_equal(d['body'],np.tile([0,0,1,1],n))
    np.testing.assert_array_equal(d['index'],np.repeat(d['index'][::4],4,axis=0))
    ms = {k:v.reshape(n,4) for k,v in center.base.prior.measures(d).items()}
    base,new = ms['legal'][:,0],ms['legal'][:,3]
    lost = base&~new
    def summarize(m):
        return m.sum(0).tolist()
    delay = d['late'].reshape(n,4)
    flagged = delay>=1
    rescue = center.base.delta(ms['all_nine'][:,3],ms['all_nine'][:,2],np.ones(n,bool))
    change = np.linalg.norm(d['z'][::4]-d['z'][3::4],axis=1)
    lag = np.stack([d['lag'][::4],d['lag'][3::4]])
    return dict(coverage={k:summarize(m) for k,m in ms.items()},
           nominal_ids=[np.flatnonzero(ok).tolist() for ok in ms['legal'].T],
           similarity=np.median(d['similarity'].reshape(n,4)[:,:2],axis=0).tolist(),
           movement_change=np.percentile(change,[0,50,100]).tolist(),
           median_abs_lag=np.median(abs(lag),axis=1).tolist(),
           reversal=summarize(flagged),displaced=int(lost.sum()),warnings=summarize(flagged&lost[:,None]),
           flagged_ids=np.flatnonzero(flagged[:,3]).tolist(),rescue=rescue,
           gate=len(rescue['gain'])-len(rescue['loss'])>=2,
           warning_gate=bool(lost.any() and (flagged[:,3]&lost).sum()*2>=lost.sum()),
           trials=int(d['tested'].sum()))


def report():
    files = {Path(__file__),Path(center.__file__),Path(center.speed.__file__),Path(center.base.__file__),
             Path(center.base.prior.__file__)}
    rows = []
    cpu = 0.
    for slot in range(4):
        for name in (f'cuts-0-{slot}',f'swap-{slot}'):
            path = ROOT/f'{name}.json'
            files.add(path)
            m = _read(path)
            assert all(digest(k)==v for k,v in m['pins'].items())
            cpu += m['cpu']
        with np.load(path.with_suffix('.npz')) as f:
            rows.append(dict(f))
    d = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return dict(**score(d),teacher=check_teacher(files),cpu=cpu,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k!='pins'})
