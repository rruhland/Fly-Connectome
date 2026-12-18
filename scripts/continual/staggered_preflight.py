"""Offline only. Estimate ball positions from timestamped registered RGB pairs."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from . import async_views as vision,camera_replay as old


def validate(row,last):
    a,b,e,t = [row[k+'_ns'] for k in ('outside','wrist','encoder','ready')]
    if any(type(v) is not int or v<0 for v in (a,b,e,t)) or t<max(a,b,e):
        return 'clock'
    if last and any(row[k+'_ns']<=last[k+'_ns'] for k in ('outside','wrist','ready')):
        return 'order'
    if abs(b-e)>17_000_000:
        return 'registration'


def interpolate(previous,current,t):
    if current is None:
        return None
    b,v = current
    if t==b:
        return v
    if previous is None:
        return None
    a,u = previous
    if not a<t<b or b-a>42_000_000:
        return None
    weight = (t-a)/(b-a)
    return (1.-weight)*u+weight*v


def positions(cams,rgb,row,previous):
    from scripts.experimental.tt1061_wrist_bounce import monocular
    outer,wrist = map(vision.sight,rgb)
    current = None if wrist is None else (row['wrist_ns'],vision.ray(cams[1],wrist))
    if outer is None:
        return None,None,current
    single = monocular(cams[0],outer)
    mate = interpolate(previous,current,row['outside_ns'])
    stereo = None
    if mate is not None:
        v = vision.ray(cams[0],outer)
        if np.linalg.norm(np.cross(v[1],mate[1]))>.03:
            stereo = vision.intersect(v,mate)
    return single,stereo,current


def replay(root,rows,deadline_ms=50.,detect=positions,now=perf_counter_ns,stall=None):
    if not rows or not np.isfinite(deadline_ms) or deadline_ms<=0:
        raise ValueError('Missing data or invalid deadline')
    root = Path(root).resolve()
    reports = []
    last = previous = None
    end = 0
    initialized = False
    for i,row in enumerate(rows):
        rec = dict(index=i)
        reports.append(rec)
        why = validate(row,last)
        if why:
            rec['status'] = why
            previous = None
            continue
        last = row
        start = max(end,row['ready_ns'])
        expiry = row['outside_ns']+deadline_ms*1.e6
        if start>expiry:
            rec['status'] = 'backlog'
            previous = None
            continue
        path = (root/row['file']).resolve()
        if path.parent!=root or path.suffix!='.npy':
            raise ValueError('Expected local NPY pair')
        rgb = np.load(path,allow_pickle=False)
        if rgb.shape!=(2,480,640,3) or rgb.dtype!=np.uint8:
            raise ValueError('Expected uint8 RGB pair (2,480,640,3)')
        cams = tuple(old.lens(row[k]) for k in ('outside','wrist'))
        if not initialized:
            detect(cams,rgb,row,None)
            initialized = True
        before = now()
        single,stereo,current = detect(cams,rgb,row,previous)
        elapsed = now()-before
        end = start+elapsed+(stall(i) if stall else 0)
        previous = current
        rec.update(age_ms=(end-row['outside_ns'])*1.e-6,processing_ms=elapsed*1.e-6)
        if end>expiry:
            rec['status'] = 'late'
            previous = None
            continue
        if stereo is not None and np.isfinite(stereo).all():
            rec['both'] = stereo.tolist()
        if single is not None and np.isfinite(single).all():
            rec['outside'] = single.tolist()
        rec['status'] = 'both' if 'both' in rec else 'outside' if 'outside' in rec else 'missing'
    return dict(deadline_ms=deadline_ms,counts=dict(Counter(r['status'] for r in reports)),frames=reports)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--deadline-ms',type=float,default=50.)
    args = cli.parse_args()
    print(json.dumps(replay(args.folder,json.loads((args.folder/'frames.json').read_text()),args.deadline_ms),
                     allow_nan=False))
