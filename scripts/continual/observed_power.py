"""CL1347. Offline evidence of renewed lift from side camera and encoder records."""
import argparse
import json
from pathlib import Path

import numpy as np
from . import ready_report as report, desk_landmarks as eye
from .opening_replay import LEVER

NOTICE = ('Recorded evidence only. Apparent lift cannot establish impact, '
          'physical success, safe operation or readiness to move.')


def observe(points,t,q,delay=40.):
    pair = eye.landmarks(points)
    if pair is None or len(t)<2:
        return None
    when = pair['second_ms']
    start = when-delay
    if start-33<t[0] or start+33>t[-1]:
        return None
    marks = [p for p in points if when<=p.frame<=when+160 and p.gap is not None]
    if len(marks)<3 or marks[-1].frame-when<64-1.e-6:
        return None
    if marks[-1].frame-delay>t[-1] or any(b.frame-a.frame>85 for a,b in zip(marks,marks[1:])):
        return None
    z = (np.asarray(q)-q[0])@LEVER
    def height(x):
        return float(np.interp(x,t,z))
    speed = (height(start+33)-height(start-33))/.066
    gaps = [20*(p.gap-marks[0].gap) for p in marks]
    rise = max(d+height(p.frame-delay)-height(start) for d,p in zip(gaps,marks,strict=True))
    return dict(low_ms=when,marks=len(marks),speed_mm_s=speed,gap_mm=max(gaps),rise_mm=rise)


def review(records,estimator=observe):
    for i,(tape,samples) in enumerate(records,1):
        points = [p for p,*_ in samples]
        if any(a.read>b.read or a.frame>=b.frame for a,b in zip(points,points[1:])) or any(
                p.frame>p.read for p in points):
            raise ValueError('Invalid camera order')
        if any(not 20<=b[0]-a[0]<=50 for a,b in zip(tape,tape[1:])):
            yield dict(index=i,measurements=None)
            continue
        t,q = [v[0] for v in tape],[v[2] for v in tape]
        yield dict(index=i,measurements={str(d):estimator(points,t,q,d) for d in (10,40,70)})


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('session',type=Path,help='Folder of Ready v3 drop JSON or paired Desk CSVs')
    args = parser.parse_args()
    rows = list(review(report.records(args.session)))
    if not rows:
        parser.error('No session records')
    print(json.dumps(dict(notice=NOTICE,drops=rows),allow_nan=False,indent=2))


if __name__=='__main__':
    main()
