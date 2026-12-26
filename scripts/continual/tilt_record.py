"""CL1415. Learn optical bias after completed Ready v3 drops. Offline only."""
import argparse
from collections import deque
import json
from pathlib import Path
from statistics import median
import numpy as np

from . import flight_persistence as memory, pitch_stream as stream, ready_report as report

SLOPE = Path(__file__).resolve().parents[2]/'artifacts/cl964_drift_ready/slope.json'
NOTICE = ('Offline optical errors in equivalent degrees relative to the first activation reference. '
          'These do not identify actual paddle tilt, permission or a safe adjustment.')


def partial(marks):
    # CL965 partial arc. Stop after the first two falling intervals.
    pts = []
    start = falls = 0
    for p in marks:
        if p.gap is None or p.dx is None:
            continue
        if pts and p.frame-pts[-1].frame>85.00001:
            if start:
                break
            pts.clear()
        pts.append(p)
        if not start:
            if len(pts)>=3 and pts[-2].gap<min(pts[-3].gap,p.gap,3.8):
                start = len(pts)-2
        elif p.gap<pts[-2].gap:
            falls += 1
            if falls>=2:
                break
        elif falls:
            pts.pop()
            break
    if not start or not falls or len(pts)-start<4:
        return None
    t,h,x = np.array([(p.frame/1000,p.gap,p.dx) for p in pts[start:]]).T
    if max(h)-h[0]<1:
        return None
    t,h = t-t.mean(),h-h.mean()
    axis = t-h*(t@h)/(h@h)
    if axis@axis<.01*(t@t):
        return None
    return float(axis@(x-x.mean())/(axis@axis))


def approach(frames,stamp,lookback):
    points = [(t,*ball) for _,t,_,ball,_ in frames if ball is not None]
    moving = [p for p in points if p[0]>=stamp-lookback-1.e-8]
    for i in range(1,len(moving)-1):
        t,_,y,_ = moving[i]
        if t>=stamp and y>max(moving[i-1][2],moving[i+1][2]):
            if i<4:
                return None
            time,u,v,_ = np.array(moving[:i]).T
            a = np.column_stack((np.ones(i),time-time.mean(),v-v.mean()))
            w,_,rank,_ = np.linalg.lstsq(a,u,rcond=None)
            if rank==3:
                return float(w[1]/median(p[3] for p in points[:5]))
            return None
    return None


def crossing(data,frames,table):
    """Last approach forecast before the next flight is observed."""
    pending = deque(frames)
    vision = stream.Vision()
    at = None
    for e in data['exchanges']:
        now = e['sampled']
        seen = False
        while pending and pending[0][0]<=now:
            _,t,f,b,w = pending.popleft()
            seen |= vision.read(t,f,b,w)
        if now<data['active']:
            continue
        if not vision.last or now-vision.last[0]>.120:
            break
        fit = stream.forecast(vision.window,table,.040) if seen else None
        if fit:
            if at is not None and now>at and fit[0]>at+5/60:
                break
            at = fit[0]
    return at


def observe(data,lookback=.056):
    _,samples = report.native(data)
    if data.get('active') is None:
        return None
    active = data['active']
    wrist = data.get('onset',{}).get('wrist')
    if wrist is None:
        raise ValueError('Missing onset.wrist availability')
    frames = [stream.frame(s,m,w,data.get('survey',{}).get('blade'))
              for s,m,w in zip(data['samples'],data['marks'],wrist,strict=True)]
    tape = [(stream.number(e['sampled']),sum(stream.pitch(e['q']))) for e in data['exchanges']]
    if any(a[0]>=b[0] for a,b in zip(tape,tape[1:])):
        raise ValueError('Nonmonotone joint reads')
    if frames and frames[-1][0]>tape[-1][0]:
        raise ValueError('Missing joint history after final image')
    ref = next(e['ref'] for e in data['exchanges'] if e['sampled']>=active)
    origin = sum(stream.pitch(ref))
    at = crossing(data,frames,json.loads(stream.base.MODEL.read_text())['table'])
    pose = None
    if at is not None:
        for (t,q),(s,v) in zip(tape,tape[1:]):
            if t<=at<=s and s-t<=.085:
                pose = q+(v-q)*(at-t)/(s-t)
                break
    grant = next((t for now,t,*_ in frames if now>=active),None)
    incoming = approach(frames,grant,lookback) if grant is not None else None
    marks = [m for m,*_ in samples]
    pair = report.optics.landmarks(marks)
    drift = 1000*pair['drift_r']/pair['interval_ms'] if pair else partial(marks)
    slope = json.loads(SLOPE.read_text())['slope']
    adjusted = None if drift is None else (drift-(incoming or 0.))/slope
    return dict(origin=origin,pose=pose,incoming=incoming,adjusted=adjusted,
                full=bool(pair),end=tape[-1][0])


class Session:
    def __init__(self):
        self.memory = memory.Memory()
        self.home = self.end = None

    def replay(self,data):
        if self.end is not None and data.get('active') is not None and stream.number(data['active'])<=self.end:
            raise ValueError('Use ordered records from a single session')
        prior,_ = self.memory.read(0.)
        item = observe(data)
        if item is None:
            return dict(state='inactive')
        self.end = item['end']
        if self.home is None:
            self.home = item['origin']
        out = dict(prior=prior,seen=len(self.memory.entries),full=item['full'],
                   incoming_fit=item['incoming'] is not None,pose_fit=item['pose'] is not None)
        if item['adjusted'] is None:
            return dict(out,state='no lesson')
        pose = item['origin'] if item['pose'] is None else item['pose']
        label = item['adjusted']-(pose-self.home)
        self.memory.learn(0.,dict(adjusted=label),0.,[])
        return dict(out,state='updated',observed=label,error=label-prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    session = Session()
    rows = [session.replay(json.loads(f.read_bytes())) for f in sorted(parser.parse_args().folder.glob('*.json'))]
    if not rows:
        parser.error('Expected non-demo numeric Ready v3 files')
    print(json.dumps(dict(notice=NOTICE,records=rows),allow_nan=False,indent=2))


if __name__=='__main__':
    main()
