"""CL965. An interrupted arc can still teach a lateral correction."""
from contextlib import contextmanager
from pathlib import Path
import json
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import drift_ready as study
from .drift_ready import drift, sim

ROOT = Path('artifacts/cl965_arc_drift')
original = study.speed


def window(marks):
    points = []
    start = falls = 0
    for p in marks:
        if p.gap is None or p.dx is None:
            continue
        if points and p.frame-points[-1].frame>85:
            if start:
                break
            points.clear()
        points.append(p)
        if not start:
            if len(points)>=3 and points[-2].gap<min(points[-3].gap,p.gap,3.8):
                start = len(points)-2
        elif p.gap<points[-2].gap:
            falls += 1
            if falls>=2:
                break
        elif falls:
            points.pop()
            break
    pts = points[start:]
    if start and falls and len(pts)>=4 and max(p.gap for p in pts)-pts[0].gap>=1:
        return pts
    return []


def estimate(marks,remove_roll=True):
    pts = window(marks)
    if not pts:
        return None
    t,h,x = np.array([[p.frame*.001,p.gap,p.dx] for p in pts]).T
    t,h = t-t.mean(),h-h.mean()
    axis = t-h*(t@h)/(h@h) if remove_roll else t
    if axis@axis < .01*(t@t):
        return None
    return float(axis@(x-x.mean())/(axis@axis))


def speed(r):
    v = original(r)
    return v if v is not None else estimate(drift.eye.sim_marks(r['detections']))


def screen():
    start = process_time()
    real,digest = drift.real()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(drift.__file__),Path(drift.eye.__file__)}
    rows = []
    for name,seq in [('desk',real.items()),*drift.simulated(files)]:
        for seed,marks in seq:
            label = drift.eye.landmarks(marks)
            observed = label and 1000*label['drift_r']/label['interval_ms']
            rows.append(dict(name=name,seed=seed,observed=observed,arc=estimate(marks),raw=estimate(marks,False)))
    missing = [r for r in rows if r['name'] in ('mount3','mount-3') and r['observed'] is None]
    assert len(missing)==5
    correct = sum(bool(r['arc']) and r['arc']*int(r['name'][5:])>0 for r in missing)
    def errors(names):
        offered = [r for r in rows if r['name'] in names and r['observed'] is not None]
        def score(k):
            errs = [abs(r[k]-r['observed']) for r in offered if r[k] is not None]
            return dict(n=len(errs),mae=sum(errs)/len(errs) if errs else None)
        return dict(n=len(offered),arc=score('arc'),raw=score('raw'))
    metrics = dict(tilt=errors(['mount3','mount-3']),desk=errors(['desk']),neutral=errors(['mount0']))
    passed = correct>=4 and metrics['tilt']['arc']['mae']<3
    pins = {str(p.resolve().relative_to(Path.cwd())):drift.sha256(p.read_bytes()).hexdigest() for p in files}
    out = dict(rows=rows,correct=correct,metrics=metrics,passed=passed,pins=pins,desk=digest,cpu=process_time()-start)
    (ROOT/'screen.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(missing,correct,metrics,passed)


@contextmanager
def experiment():
    assert json.loads((ROOT/'screen.json').read_text())['passed']
    with patch.multiple(study,ROOT=ROOT,ROLES=('broad',),speed=speed):
        yield


if __name__=='__main__':
    if sys.argv[1]=='screen':
        screen()
    else:
        with experiment():
            study.generate(int(sys.argv[1]))
