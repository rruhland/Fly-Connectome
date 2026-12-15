"""CL159. Measure a signed gap after a stroke with stereo and encoders."""
from pathlib import Path
from time import process_time
import numpy as np
from . import face_entry as optical, unseen_choices_score as archive, upright_capture, unseen_capture
from .face_entry import _read,_write,digest

ROOT = Path('artifacts/cl159_signed_gap')
DATA = ROOT/'observations.npz'


def observe(t,x,q,arm,shift):
    pose = arm.pose(q)
    g = x-pose[:,:3]-shift
    n = pose[:,3:]
    j = np.linalg.norm(g,axis=1).argmin()
    raw = np.r_[t[j],g[j]]
    adjacent, = np.where(np.diff(t)==1)
    def dense(v):
        a = np.arange(1,8)[None,:,None]/8
        extra = v[adjacent,None]+a*(v[adjacent+1]-v[adjacent])[:,None]
        return np.vstack([v,extra.reshape(-1,v.shape[1])])
    step,h,b = dense(t[:,None])[:,0],dense(g),dense(n)
    b /= np.maximum(1.e-9,np.linalg.norm(b,axis=1,keepdims=True))
    use, = np.where(optical.pass_check.disk_distance(h,b)<=.020)
    first = use[step[use].argmin()] if len(use) else np.linalg.norm(h,axis=1).argmin()
    return np.r_[step[first],h[first],int(bool(len(use))),raw]


def measure(ticks,arm,shift):
    samples = [(j,h['x'][:3],h['q']) for j,h in enumerate(ticks)
               if h['x'] is not None and h['x'][4]<-.85 and h['x'][1]<0]
    if not samples:
        return np.full(9,np.nan)
    return observe(*map(np.asarray,zip(*samples)),arm,shift)


def capture():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    src = optical.pass_check.stereo.ROOT/'results.json'
    shift = np.array(_read(src)['observations'][0])
    arm = body.Arm()
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,body.MODEL,archive.ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (body,archive,optical,optical.pass_check,upright_capture,unseen_capture))
    rows = []
    for panel,(source,d) in enumerate(zip((upright_capture,unseen_capture),archive.load()[:2])):
        for j,(i,k,p) in enumerate(source.points(files)):
            assert d['index'][j]==i and d['leg'][j]==k and p['card']['id']==d['launch'][j]
            w = p['windows'][k]
            assert p['credit'][k]['legal']==d['outcome'][j,0,0]
            observed = measure(w['ticks'],arm,shift)
            rows.append(dict(panel=panel,index=i,launch=d['launch'][j],observation=observed))
    np.savez_compressed(DATA,shift=shift,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(k.resolve().relative_to(Path.cwd())):digest(k) for k in files}))


if __name__=='__main__':
    capture()
