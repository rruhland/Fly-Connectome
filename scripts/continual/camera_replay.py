"""Read-only analysis of rectified RGB pairs. No camera, USB or motor calls."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np


def reject(row,previous=None):
    a,b,e,t = (row[k+'_ns'] for k in ('outside','wrist','encoder','ready'))
    if any(type(v) is not int or v<0 for v in (a,b,e,t)) or t<max(a,b,e):
        return 'clock'
    if previous and any(row[k+'_ns']<=previous[k+'_ns'] for k in ('outside','wrist','ready')):
        return 'order'
    if abs(a-b)>4_000_000:
        return 'skew'
    if abs(e-b)>17_000_000:
        return 'registration'
    if t-min(a,b)>50_000_000:
        return 'age'


def lens(v):
    from scripts.experimental.tt18_view import CameraFit
    eye,R,f = np.asarray(v['eye'],float),np.asarray(v['rotation'],float),float(v['focal'])
    if (eye.shape!=(3,) or R.shape!=(3,3) or not np.isfinite(eye).all() or not np.isfinite(f)
        or f<=0 or not np.allclose(R@R.T,np.eye(3),atol=1.e-6) or np.linalg.det(R)<0):
        raise ValueError('Bad registered pinhole')
    return CameraFit(eye,R,f,640,480)


def read(cameras,frames):
    from scripts.experimental.tt1061_wrist_bounce import hybrid,monocular
    from .ball_color import automatic
    from .drop_silhouette import ball
    a,b = (automatic(v) or ball(v) for v in frames)
    p = hybrid(*cameras,a,b)
    if p is not None:
        return p,'both'
    if a is not None:
        return monocular(cameras[0],a),'outside'
    if b is not None:
        return monocular(cameras[1],b),'wrist'
    return None,'missing'


def audit(root,detect=read):
    root = Path(root).resolve()
    rows = json.loads((root/'frames.json').read_text())
    if not rows:
        raise ValueError('Empty recording')
    prev = None
    pairs = sha256()
    samples,latency,ages,gaps = [],[],[],[]
    for row in rows:
        why = reject(row,prev)
        if why:
            samples.append((why,None))
            continue
        if prev is not None:
            gaps.append((row['wrist_ns']-prev['wrist_ns'])*1.e-6)
        prev = row
        ages.append((row['ready_ns']-min(row['wrist_ns'],row['outside_ns']))*1.e-6)
        path = (root/row['file']).resolve()
        if path.parent!=root or path.suffix!='.npy':
            raise ValueError('Expected local NPY pair')
        rgb = np.load(path,allow_pickle=False)
        if rgb.shape!=(2,480,640,3) or rgb.dtype!=np.uint8:
            raise ValueError('Expected two 640 by 480 uint8 RGB images')
        pairs.update(rgb.tobytes())
        rig = [lens(row[k]) for k in ('outside','wrist')]
        if not latency:
            detect(rig,rgb)  # build native detector and warm imports separately
        start = perf_counter_ns()
        p,method = detect(rig,rgb)
        latency.append((perf_counter_ns()-start)*1.e-6)
        if p is not None and not np.isfinite(p).all():
            raise ValueError('Nonfinite observation')
        samples.append((method,None if p is None else p.tolist()))
    def stats(x):
        return np.percentile(x,[50,95,99,100]).tolist() if x else []
    return dict(counts=dict(Counter(k for k,_ in samples)),accepted=len(latency),total=len(rows),
                accepted_sha256=pairs.hexdigest(),perception_ms=stats(latency),age_ms=stats(ages),
                gaps_ms=stats(gaps),over_60hz=sum(t>1.e3/60 for t in latency),
                over_30hz=sum(t>1.e3/30 for t in latency),observations=samples)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    opts = parser.parse_args()
    print(json.dumps(audit(opts.recording),allow_nan=False))
