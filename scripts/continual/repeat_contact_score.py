"""CL201. Geography and stability of scored native strikes."""
from pathlib import Path
from time import process_time
import numpy as np
from .repeat_contact import impact,ROOT,DATA,_write,_read,digest
from .impact_contrast import norm,dot


def disk(r,n):
    z = dot(r,n)
    tangent = r-z*n
    point = n*np.clip(z,-.006,.006)+tangent*np.minimum(1.,.076/np.maximum(1.e-12,norm(tangent)[...,None]))
    normal = r-point
    return point,normal/np.maximum(1.e-12,norm(normal)[...,None])


def compare(s,m,use):
    valid = s['hit']&use[:,None]
    y = m['outcome'][...,0]
    i,j,k = np.where((valid&y)[:,:,None]&(valid&~y)[:,None,:])
    _,inv,n = np.unique(i,return_inverse=True,return_counts=True)
    weight = 1./(len(n)*n[inv])
    r = m['pre'][...,:3]-m['approach'][...,4:7]
    arm,normal = disk(r,s['face'])
    v = s['center']+np.cross(s['angular'],arm)-s['incoming']
    rest = s['out']-s['incoming']-impact.GAIN*normal*dot(v,normal)
    def rms(e):
        return float(np.sqrt(weight@norm(e[i,j]-e[i,k])**2))
    a,b = rms(s['rest']),rms(rest)
    return dict(n=len(n),pairs=len(i),face=a,disk=b,reduction=1-(b/a)**2)


def repeat(s,m,use):
    hit = s['hit'][:,1:]
    lost = ~m['outcome'][:,1:].astype(bool)
    radius = s['radius']
    rim = np.maximum(radius[:,1:],radius[:,:1])>.076
    inside = np.maximum(radius[:,1:],radius[:,:1])<.070
    def stats(mask):
        n = mask.sum()
        def count(k):
            return int((mask&k).sum())
        return dict(n=int(n),retained=int((~lost[mask]).sum()),missing=count(lost&~hit),
                    rim=count(lost&hit&rim),other=count(lost&hit&~rim))
    def changes(mask):
        i,j = np.where(mask&hit)
        if not len(i):
            return dict(n=0)
        j += 1
        def delta(a):
            return a[i,j]-a[i,0]
        def summary(v):
            return np.percentile(norm(v),[50,90]).tolist()
        dt = delta(m['approach'][...,:1])
        ball = delta(m['pre'][...,:3])-dt*s['incoming'][i,j]
        return dict(n=len(i),dt_ms=summary(1000*dt),ball_mm=summary(1000*ball),
                    **{k:summary(delta(s[k])) for k in ('face','center','incoming','error','out')})
    bins = np.digitize(radius[:,:1],[.05,.07])
    mask = np.broadcast_to(use[:,None],lost.shape)
    return dict(inputs=len(set(m['index'][use])),commands=int(use.sum()),all=stats(mask),
                bins=[stats(mask&(bins==k)) for k in range(3)],paired=changes(mask),
                interior=changes(mask&inside),lost_interior=changes(mask&inside&lost))


def report():
    start = process_time()
    meta = ROOT/'checks.json'
    checks = _read(meta)
    assert all(digest(f)==h for f,h in checks['pins'].items())
    d,b,m,files = impact.load()
    with np.load(DATA) as f:
        a = dict(f)
    i,j = np.where((d['panel'][:,None]==1)&m['outcome'][...,0])
    np.testing.assert_array_equal(a['index'],i)
    np.testing.assert_array_equal(a['action'],j)
    for k in ('approach','pre','exit','outcome'):
        np.testing.assert_array_equal(a[k] if k=='outcome' else a[k][:,0],m[k][i,j])
    s = impact.measurements(m)
    t = impact.measurements(a)
    panels = []
    for g in range(2):
        ix = (d['panel']==1)&(b['group']==g)
        panels.append(dict(disk=compare(s,m,ix),repeat=repeat(t,a,ix[i])))
    def pass_group(p):
        x,_,z = p['repeat']['bins']
        return p['disk']['reduction']>=.5 and x['retained']*z['n']>z['retained']*x['n']
    files.update([meta,DATA,Path(__file__)])
    return dict(panels=panels,advance=all(map(pass_group,panels)),cpu=checks['cpu']+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['cpu'])
    for p in r['panels']:
        print(p)
