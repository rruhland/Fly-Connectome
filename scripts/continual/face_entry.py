"""CL084. Post-action distance from the center using only camera and encoder tracks."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import support as b,pass_feedback as pass_check
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl084_face_entry')
DATA = ROOT/'optical.npz'
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('closest','sample','entry','fallback')


def entry(t,offset,normal,steps):
    if not len(t):
        return np.full(2,np.nan)
    k = np.flatnonzero(np.diff(t)==1)
    a = np.arange(1,steps)/steps
    def dense(x):
        extra = x[k,None]+a[:,None]*(x[k+1]-x[k])[:,None]
        return np.vstack([x,extra.reshape(-1,x.shape[1])])
    time = dense(t[:,None])[:,0]
    g,n = dense(offset),dense(normal)
    norm = np.linalg.norm(n,axis=1)
    n /= np.maximum(norm[:,None],1.e-9)
    use = np.flatnonzero((norm>.5)&(pass_check.disk_distance(g,n)<=.020))
    if not len(use):
        return np.full(2,np.nan)
    j = use[time[use].argmin()]
    return np.array([time[j],np.linalg.norm(np.cross(g[j],n[j]))])


def measure(ticks,arm,shift):
    packets = [(i,t['x'][:3],t['q']) for i,t in enumerate(ticks) if t['x'] is not None and t['x'][4]<-.85]
    if not packets:
        return np.full((len(ROLES),2),np.nan)
    ix,x,q = zip(*packets)
    pose = arm.pose(q)
    g = np.asarray(x)-pose[:,:3]-shift
    n = pose[:,3:]
    j = np.linalg.norm(g,axis=1).argmin()
    nearest = np.array([ix[j],np.linalg.norm(np.cross(g[j],n[j]))])
    coarse,fine = [entry(np.asarray(ix),g,n,s) for s in (1,8)]
    return np.stack([nearest,coarse,fine,fine if np.isfinite(fine).all() else nearest])


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    source = pass_check.stereo.ROOT/'results.json'
    reg = _read(source)
    assert all(digest(k)==h for k,h in reg['pins'].items())
    shift = np.array(reg['observations'][0])
    files = {PLAN,Path(__file__),source,body.MODEL,DATA}
    files.update(Path(o.__file__) for o in (body,pass_check,b))
    rows = []
    for panel,(path,folder) in enumerate(b.PANELS):
        signatures = _read(folder/'fixed.json')['files']
        files.update([path,folder/'fixed.json'])
        with np.load(path) as f:
            index = f['index']
        for slot,(i,j,k) in enumerate(index):
            src = folder/f'fixed-{i:02}.json.gz'
            assert digest(src)==signatures[i]
            files.add(src)
            w = _read(src)['points'][j]['windows'][k]
            rows.append(dict(index=(panel,slot,i,j,k),readout=measure(w['ticks'],arm,shift)))
    np.savez_compressed(DATA,shift=shift,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
