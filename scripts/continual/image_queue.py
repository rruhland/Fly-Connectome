"""CL492. Estimate what early per-image work buys before a joint reading arrives."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from . import encoder_start as start
from .encoder_start import guard,shadow
from .shadow import vision


def geometry(cams, outer, wrist, row, previous):
    from scripts.experimental.tt1061_wrist_bounce import monocular
    current = None if wrist is None else (row['wrist_ns'],vision.vision.ray(cams[1],wrist))
    if outer is None:
        return None,None,current
    single = monocular(cams[0],outer)
    mate = vision.interpolate(previous,current,row['outside_ns'])
    stereo = None
    if mate is not None:
        ray = vision.vision.ray(cams[0],outer)
        if np.linalg.norm(np.cross(ray[1],mate[1]))>.03:
            stereo = vision.vision.intersect(ray,mate)
    return single,stereo,current


def extract(root,rows,reference=False):
    root = Path(root).resolve()
    samples = []
    last = previous = None
    for row in rows:
        reason = vision.validate(row,last)
        if reason:
            raise ValueError(reason)
        last = row
        path = (root/row['file']).resolve()
        if path.parent!=root or path.suffix!='.npy':
            raise ValueError('Invalid frame')
        rgb = np.load(path,allow_pickle=False)
        if rgb.shape!=(2,480,640,3) or rgb.dtype!=np.uint8:
            raise ValueError('Invalid image pair')
        cams = tuple(vision.old.lens(row[k]) for k in ('outside','wrist'))
        if not samples:
            vision.positions(cams,rgb,row,None)
        t0 = perf_counter_ns()
        a = vision.vision.sight(rgb[0])
        t1 = perf_counter_ns()
        b = vision.vision.sight(rgb[1])
        t2 = perf_counter_ns()
        data = geometry(cams,a,b,row,previous)
        t3 = perf_counter_ns()
        if reference:
            checked = vision.positions(cams,rgb,row,previous)
            for p,q in zip(data[:2],checked[:2],strict=True):
                np.testing.assert_array_equal(p,q)
        previous = data[2]
        samples.append((cams,a,b,(t1-t0,t2-t1,t3-t2)))
    return samples


def timeline(rows,costs,early):
    jobs = []
    if len(rows)!=len(costs) or not rows:
        raise ValueError('Expected one cost triple per image pair')
    for i,row in enumerate(rows):
        for j,name in enumerate(('outside','wrist')):
            arrival = row[name+'_ready_ns']
            if type(arrival)!=int or arrival<row[name+'_ns']:
                raise ValueError('Invalid image delivery')
            jobs.append((arrival if early else max(arrival,row['ready_ns']),i,j))
    free = 0
    done = [0]*len(rows)
    for at,i,j in sorted(jobs):
        if costs[i][j]<0:
            raise ValueError('Negative image time')
        free = max(free,at)+costs[i][j]
        done[i] = max(done[i],free)
    free = 0
    for i,row in enumerate(rows):
        if costs[i][2]<0:
            raise ValueError('Negative registration time')
        free = max(free,done[i],row['ready_ns'])+costs[i][2]
        yield free


def replay(rows,data,samples,early,costs=None,compare=None):
    if costs is None:
        costs = [s[3] for s in samples]
    stamp,ticks,_ = shadow.validate(data)
    previous = None
    reports = []
    for row,entry,end in zip(rows,samples,timeline(rows,costs,early),strict=True):
        age = end-row['outside_ns']
        r = dict(status='missing',age_ms=age*1.e-6)
        if age>shadow.DELAY:
            previous = None
            r['status'] = 'late'
        else:
            single,stereo,previous = geometry(*entry[:3],row,previous)
            for k,p in [('both',stereo),('outside',single)]:
                if p is not None and np.isfinite(p).all():
                    r.update(status=k)
                    r[k] = p.tolist()
                    break
        reports.append(r)
    packets,times,issues = guard.timed(rows,reports,stamp,ticks)
    result = guard.rehearse(data,packets,times,compare)
    result.update(images=dict(Counter(r['status'] for r in reports)),issues=issues,
                  age_ms=np.percentile([r['age_ms'] for r in reports],[50,95,99,100]).tolist())
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    root = cli.parse_args().folder
    rows,data = [json.loads((root/f'{name}.json').read_text()) for name in ('frames','control')]
    samples = extract(root,rows)
    print(json.dumps({k:replay(rows,start.quantized(data),samples,k=='early') for k in ('early','wait')},
                     allow_nan=False,indent=2))
