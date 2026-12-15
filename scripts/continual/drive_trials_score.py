"""CL161–162. Separate conditional opportunities from forecast-based deployment."""
from pathlib import Path
import sys
import numpy as np
from . import drive_trials as trial,pan_drive,low_sweep
from .drive_trials import prior,digest,_read,_write


def load(motor):
    files = {Path(__file__),Path(trial.__file__),Path(motor.__file__)}
    rows,cpu = [],0.
    for s in range(4):
        path = motor.ROOT/f'trial-{s}.json'
        z = _read(path)
        assert all(digest(f)==h for f,h in z['pins'].items())
        cpu += z['cpu']
        files.update([path,path.with_suffix('.npz')])
        with np.load(path.with_suffix('.npz')) as f:
            rows.append(dict(f))
    a = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    order = np.lexsort((a['index'],a['panel']))
    d = {k:v[order] for k,v in a.items()}
    banks = prior.source.load()[0]
    base = {k:np.concatenate([b[k] for b in banks]) for k in banks[0]}
    for key in ('index','launch','group','leg'):
        np.testing.assert_array_equal(d[key],base[key])
    np.testing.assert_array_equal(d['outcome'][:,0],base['outcome'][:,0])
    np.testing.assert_array_equal(d['approach'][:,0],base['approach'][:,0])
    np.testing.assert_allclose(d['u'][:,0],base['u'][:,0],atol=1.e-10,rtol=0)
    if motor is pan_drive:
        np.testing.assert_array_equal(d['u'][:,1,:20],d['u'][:,4,:20])
    with np.load(prior.ROOT/'predictions.npz') as f:
        np.testing.assert_allclose(d['forecast'][103:],f['predictions'][prior.ROLES.index('both')],atol=1.e-10,rtol=0)
    for j,(k,flag) in enumerate((('estimate','first'),('onset','last'))):
        np.testing.assert_array_equal(d[flag],[motor.use(v,g) for v,g in zip(base[k],d['forecast'][:,j])])
    return d,base,cpu,files


def evaluate(d,b,mask):
    i, = np.where(mask)
    old = b['outcome'][i]
    baseline = b['outcome'][i,b['fixed'][i]]
    y = d['outcome'][i]
    j = d['index'][i]
    def counts(v,ref,all_old):
        gained = v&~ref[:,None]
        lost = ~v&ref[:,None]
        new = v&~all_old.any(1)[:,None]
        return dict(count=v.sum(0).tolist(),reference=int(ref.sum()),gain=gained.sum(0).tolist(),
                    lost=lost.sum(0).tolist(),new=new.sum(0).tolist(),ids=j[new[:,1]].tolist(),
                    policy_saved=j[gained[:,-1]].tolist(),policy_lost=j[lost[:,-1]].tolist())
    a = d['approach'][i]
    hit = a[:,:,18]==1
    offset = 1000*(a[:,:,1:4]-a[:,:,4:7])
    def med(x):
        return np.median(np.abs(x),axis=0).tolist() if len(i) else None
    return dict(n=len(i),hit=hit.sum(0).tolist(),forward=(hit&(d['exit'][i,:,3]>0)).sum(0).tolist(),
                gap_mm=med(offset[:,1]),primary_tracking=med(a[:,1,10:15]-d['q'][i,1]),
                primary_clock=med(60*a[:,1,0]-(14-b['start_pad'][i])-.125-d['clock'][i,1]),
                legal=counts(y[:,:,0],baseline[:,0],old[:,:,0]),
                stable=counts(y.all(2),baseline.all(1),old.all(2)),
                chosen=[int(d[k][i].sum()) for k in ('first','last')])


def report(motor):
    d,b,cpu,files = load(motor)
    high = motor is pan_drive
    side = (b['observation'][:,3]>0)==high
    miss = side&(b['approach'][:,0,18]==0)
    f = b['onset']
    wide = ((abs(f[:,0])>=.16)&(f[:,1]>=1.20)) if high else abs(f[:,0])>=.20
    practice = d['panel']==0
    groups = []
    for ix in (practice,~practice,~practice&(d['group']==0),~practice&(d['group']==1)):
        groups.append({k:evaluate(d,b,ix&m) for k,m in dict(all=np.ones_like(miss),miss=miss,
                                                               wide=miss&wide).items()})
    capability = all(g['miss']['stable']['new'][1]>=n for g,n in zip(groups[:2],(2,1)))
    def ready(g):
        y,s = g['all']['legal'],g['all']['stable']
        return y['gain'][-1]>0 and y['lost'][-1]==0 and s['gain'][-1]>=s['lost'][-1]
    return dict(groups=groups,roles=['stock',*motor.ROLES,'policy'],capability=capability,
                live=all(map(ready,groups[2:])),cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    motor = dict(pan=pan_drive,low=low_sweep)[sys.argv[1]]
    r = report(motor)
    _write(motor.ROOT/'results.json',r)
    print(r['roles'],r['capability'],r['live'],r['cpu'])
    for g in r['groups']:
        for name in ('miss','wide'):
            v = g[name]
            print(name,v['n'],v['hit'],v['forward'],v['legal']['count'],v['stable']['count'],v['stable']['new'])
        for k in ('legal','stable'):
            v = g['all'][k]
            print(k,v['reference'],v['count'][-1],v['gain'][-1],v['lost'][-1])
