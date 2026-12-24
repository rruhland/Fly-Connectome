"""CL963. What can the learner know about directional bias before another drop?"""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

from . import desk_landmarks as eye, rebound_cross as swap, unseen_mount as tilt

ROOT = Path('artifacts/cl963_drop_drift')


class Direction:
    def __init__(self):
        self.speeds = []
        self.distances = []

    def prediction(self):
        a = self.speeds
        return dict(zero=0., first=a[0] if a else 0., last=a[-1] if a else 0.,
                    average=mean(a) if a else 0.,
                    displacement=mean(self.distances) if a else 0.)

    def update(self, label):
        if label is not None:
            self.speeds.append(1000*label['drift_r']/label['interval_ms'])
            self.distances.append(label['drift_r'])


def real():
    raw = subprocess.check_output(['git','show',eye.DESK])
    records = {i:[] for i in range(51,59)}
    for r in csv.DictReader(io.StringIO(raw.decode())):
        if float(r['read_ms'])>=0:
            records[int(r['id'])].append(eye.Mark(float(r['frame_ms']),float(r['read_ms']),
                 *[float(r[k]) if r[k] else None for k in ('gap_r','dx_r')]))
    return records, sha256(raw).hexdigest()


def observe(marks):
    """Record first reversal using only delivered marks. Later score its lead."""
    left = mid = seen = None
    for p in marks:
        if p.gap is None or p.dx is None:
            continue
        if left and mid.gap<min(left.gap,p.gap,3.8):
            if seen is None:
                seen = p.read
            else:
                return seen,p.read
        left,mid = mid,p
    return seen,None


def sequence(stream):
    prior = Direction()
    records = []
    for key,marks in stream:
        forecast = prior.prediction()
        seen, ready = observe(marks)
        label = eye.landmarks(marks)
        assert (ready is None)==(label is None)
        actual = lead = None
        if label:
            actual = 1000*label['drift_r']/label['interval_ms']
            lead = label['second_ms']-seen
        records.append(dict(key=key,history=len(prior.speeds),forecast=forecast,actual=actual,
                            first=seen, ready=ready, lead=lead,label=label))
        prior.update(label)
    return records


def grade(rows):
    scored = [r for r in rows[1:] if r['label']]
    if not scored:
        return dict(n=len(rows),later=0)
    errors = {k:[abs(r['actual']-r['forecast'][k]) for r in scored]
              for k in ('average','first','last','zero')}
    distance = {k:mean(e*r['label']['interval_ms']/1000 for e,r in zip(values,scored,strict=True))
                for k,values in errors.items()}
    distance['displacement'] = mean(abs(r['forecast']['displacement']-r['label']['drift_r']) for r in scored)
    saved = [b-a for b,a in zip(errors['zero'],errors['average'],strict=True)]
    i = saved.index(max(saved))
    def half(omit):
        def total(k):
            return sum(e for j,e in enumerate(errors[k]) if j!=omit)
        return total('zero')>0 and 2*total('average')<=total('zero')
    return dict(n=len(rows),later=len(scored),updated=sum(bool(r['history']) for r in scored),
                mae={k:mean(v) for k,v in errors.items()},distance=distance,
                correct=sum(r['actual']*r['forecast']['average']>0 for r in scored),
                passed=half(None) and half(i), omit=scored[i]['key'])


def simulated(files):
    def read(p):
        files.add(p)
        return swap.job.sim.play.read(p)
    for a in tilt.ANGLES:
        drops = [r for g in range(4) for r in read(tilt.path(a,g)) if r['level'] is not None]
        assert len(drops)==12
        yield f'mount{a}',[(r['seed'],eye.sim_marks(r['detections'])) for r in drops]
    for g in range(4):
        rows = [r for root,k in ((swap.source.ROOT,'reset'),(swap.ROOT,'broad'))
                for r in read(root/f'part-{g}.json.gz') if r['role']==k and r['level'] is not None]
        assert len(rows)==8
        yield f'room{g}',[(f"{r['seed']}-{r['level']}",eye.sim_marks(r['detections']))
                          for r in sorted(rows,key=lambda r:(r['level'],r['seed']))]


def main():
    start = process_time()
    files = {Path(__file__),Path(eye.__file__),ROOT/'PROTOCOL.md'}
    desk, digest = real()
    groups = dict(desk=sequence(desk.items()))
    groups.update({name:sequence(stream) for name,stream in simulated(files)})
    scores = {k:grade(v) for k,v in groups.items()}
    data = dict(scores=scores,groups=groups,desk={eye.DESK:digest},
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    for k,v in scores.items():
        print(k,v['later'],v.get('correct'),{a:round(b,2) for a,b in v.get('mae',{}).items()},v.get('passed'))
    print([(r['key'],round(r['actual'],1),round(r['lead']-40)) for r in groups['desk']])
    print(scores['desk']['distance'],data['cpu'])


if __name__=='__main__':
    main()
