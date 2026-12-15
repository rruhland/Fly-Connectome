"""CL074. Paired stable gains by twist and table panel."""
from pathlib import Path
import numpy as np
from . import return_roll as job
from .return_roll import ROOT,ROLES,_read,_write,digest


def score(win,stable):
    out = {}
    for i,k in enumerate(ROLES):
        z = stable[:,:,i]
        base = stable[:,:,0]
        change = z.sum(1)-base.sum(1)
        out[k] = dict(legal=int(win[:,:,i].sum()),stable=int(z.sum()),gained=int((z&~base).sum()),
                      lost=int((~z&base).sum()),by_twist=z.sum(1).tolist(),positive=int((change>0).sum()),
                      vs_image_added=int((z&~stable[:,:,4]).sum()),vs_image_lost=int((~z&stable[:,:,4]).sum()))
    return out


def criteria(g):
    failed = all(m['after_miss']['stable']>=m['stay']['stable']+5 and
                 m['after_miss']['stable']>m['reverse']['stable'] and
                 m['after_miss']['legal']>max(m['stay']['legal'],m['reverse']['legal']) and
                 m['after_miss']['positive']>=3 for m in g.values())
    fine = all(m['after_miss']['stable']>m['sign']['stable'] for m in g.values())
    success = all(m['after_success']['stable']>=m['appearance']['stable']+2 and
                  m['after_success']['legal']>=m['appearance']['legal'] for m in g.values())
    return dict(failed_drop=failed,fine=fine,successful_drop=success)


def report():
    win,stable,files,cpu = [],[],[Path(__file__)],0.
    groups = _read(job.observer.ROOT/'results.json')['groups']
    for i,angle in enumerate(job.observer.job.ANGLES):
        files.append(ROOT/f'trials-{i}.json')
        data = _read(files[-1])
        assert all(digest(k)==v for k,v in data['pins'].items())
        np.testing.assert_array_equal(data['rolls'],np.r_[job.offsets(groups,i),angle])
        cpu += data['cpu']
        with np.load(files[-1].with_suffix('.npz')) as f:
            if i==0:
                ref = f['u'][:,0]
                launch = f['launch']
            np.testing.assert_array_equal(f['u'][:,0],ref)
            np.testing.assert_array_equal(f['launch'],launch)
            np.testing.assert_array_equal(f['index'],np.arange(148,244))
            assert np.abs(f['u']).max()<=.8
            win.append(f['win'])
            stable.append(f['stress'].all(-1))
    win,stable = np.stack(win),np.stack(stable)
    assert win.shape==(4,96,len(ROLES)) and not np.any(stable&~win)
    groups = {k:score(win[:,ix],stable[:,ix]) for k,ix in [('later',slice(55)),('earned',slice(55,None))]}
    return dict(groups=groups,criteria=criteria(groups),trials=int(win.size+2*win.sum()),cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],d['cpu'],d['trials'])
    for k,g in d['groups'].items():
        for name,x in g.items():
            print(k,name,*x.values())
