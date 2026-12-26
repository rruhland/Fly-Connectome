"""CL1348. Offline estimation of the motion missed between two camera exposures."""
from pathlib import Path
from statistics import median
import argparse
import json
import numpy as np

from .observed_power import eye,LEVER,report,NOTICE,review as evaluate


def intersect(dt,z):
    """Fit the corner between two free flights. Milliseconds and millimeters."""
    dt,y = np.asarray(dt),np.asarray(z)
    if (dt.ndim!=1 or y.shape!=dt.shape or len(dt)<6 or not np.isfinite([dt,y]).all()
            or np.any(np.diff(dt)<=0) or np.max(np.diff(dt))>85):
        return None
    # Adding gravity makes the two velocity segments linear in time.
    adjusted = y+.004905*dt**2
    best = None
    for cut in range(-48,49):
        if (dt<cut).sum()<3 or (dt>cut).sum()<3:
            continue
        x = dt-cut
        basis = np.column_stack((np.ones_like(x),np.minimum(0,x),np.maximum(0,x)))
        w,_,_,_ = np.linalg.lstsq(basis,adjusted,rcond=None)
        before,after = w[1:]-.00981*cut
        if before>=0 or after<=0:
            continue
        error = np.mean((basis@w-adjusted)**2)
        if best is None or error<best[0]:
            best = error,cut,before,after
    if best is None:
        return None
    error,cut,before,after = best
    return dict(offset_ms=cut,approach=float(before),departure=float(after),
                rise_mm=float(after**2/.01962),residual_mm=float(np.sqrt(error)))


def observe(points,t,q,delay=40.,absolute=None):
    pair = eye.landmarks(points)
    if not pair or len(t)<2:
        return None
    low = pair['second_ms']
    height = (np.asarray(q)-q[0])@LEVER
    def pose(x):
        return float(np.interp(x,t,height))
    window = [p for p in points if p.frame>pair['first_ms'] and abs(p.frame-low)<=148
              and p.gap is not None and t[0]<=p.frame-delay<=t[-1]
              and (absolute is None or p.frame in absolute)]
    y = [absolute[p.frame] if absolute is not None else 20*p.gap+pose(p.frame-delay) for p in window]
    arc = intersect([p.frame-low for p in window],y)
    if not arc:
        return None
    hit = low+arc['offset_ms']-delay
    if hit-33<t[0] or hit+33>t[-1]:
        return None
    return dict(arc,low_ms=low,speed_mm_s=(pose(hit+33)-pose(hit-33))/.066)


def review(records):
    yield from evaluate(records,observe)


def absolute(data):
    if data['active'] is None:
        return {}
    held = []
    result = {}
    for s,(face,ball,_) in zip(data['samples'],data['marks'],strict=True):
        if s['sampled']<data['active']:
            if len(held)<5:
                if face and ball:
                    held.append(ball[2])
                else:
                    held.clear()
        elif len(held)==5 and ball:
            result[round(1000*(s['stamp']-data['active']),5)] = -20*ball[1]/median(held)
    return result


def native(data):
    tape,samples = report.native(data)
    row = next(review([(tape,samples)]))
    view = row['measurements']
    if view is not None:
        points = [p for p,*_ in samples]
        t,q = [v[0] for v in tape],[v[2] for v in tape]
        view['absolute'] = observe(points,t,q,40,absolute(data))
    return view


def session(folder):
    if (folder/'optical.csv').exists():
        yield from review(report.records(folder))
        return
    last = None
    for i,p in enumerate(sorted(folder.glob('*.json')),1):
        data = json.loads(p.read_bytes())
        if data.get('active') is not None:
            start = report.number(data['active'])
            if last is not None and start<=last:
                raise ValueError('Expected one timestamp-ordered session')
            last = start
        yield dict(index=i,measurements=native(data))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('session',type=Path)
    rows = list(session(parser.parse_args().session))
    if not rows:
        parser.error('No session records')
    print(json.dumps(dict(notice=NOTICE,drops=rows),allow_nan=False,indent=2))
