"""CL1160. Compare observed drift with launch and exit velocities in simulation only."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
from time import process_time
import numpy as np

from . import drift_split as estimator,drop_switch as run
from .desk_landmarks import Mark

ROOT = Path('artifacts/cl1160_drift_split')
METRICS = ('incoming','outgoing','change')


def camera(detections):
    radii = []
    for d in detections:
        if d['gate']['verified']:
            at = d['gate']['read']
            break
        if len(radii)<5:
            if d['ball'] and d['face']:
                radii.append(d['ball'][2])
            else:
                radii.clear()
    else:
        return []
    if len(radii)!=5 or min(radii)<=0:
        return []
    radius = median(radii)
    marks = []
    for d in detections:
        gate,face,ball = d['gate'],d['face'],d['ball']
        if gate['read']<at-.1:
            continue
        h,x = (None,None) if not ball or not face else ((face[1]-ball[1])/radius,(ball[0]-face[0])/radius)
        marks.append(Mark(1000*(gate['stamp']-at),1000*(gate['read']-at),h,x))
    return marks


def grade(rows):
    valid = [r for r in rows if 'adjusted' in r and 'truth' in r]
    if not valid:
        return dict(n=0,passed=False)
    def err(r,k,m):
        return abs(r[k][m]-r['truth'][m])
    def score(k,m):
        return dict(mae=mean(err(r,k,m) for r in valid),
                    same=sum(int(r[k][m]*r['truth'][m]>0) for r in valid))
    by = [sum(err(r,'simple','change')-err(r,'adjusted','change') for r in valid if r['group']==g)
          for g in range(4)]
    return dict(n=len(valid),passed=len(valid)>=16 and sum(by)-max(by)>0,by=by,
                scores={k:{m:score(k,m) for m in METRICS} for k in ('simple','adjusted')})


def main():
    start = process_time()
    source = run.ROOT/'results.json'
    files = {Path(__file__),Path(estimator.__file__),Path(estimator.optical.__file__),
             Path(estimator.optical.spot.__file__),ROOT/'PROTOCOL.md',source,
             *map(Path,json.loads(source.read_text())['pins'])}
    data = estimator.recorded()
    real = estimator.read(data)
    simulated = {k:[] for k in run.ROLES}
    for g in range(4):
        for r in run.play.sim.play.read(run.path(g)):
            if r['level'] is None:
                continue
            marks = camera(r['detections'])
            row = dict(estimator.describe(marks),seed=r['seed'],group=g)
            if r['contacts']:
                rng = np.random.default_rng(r['seed'])
                rng.random(3)
                a = float((rng.uniform(-.055,.055,2)[1]+run.bias(g,r['offer']))/.020)
                b = r['contacts'][0]['outgoing'][1]/.020
                row.update(truth=dict(incoming=a,outgoing=b,change=b-a))
            if 'adjusted' in row:
                for shear in (-.15,.15):
                    shifted = [replace(m,dx=m.dx+shear*m.gap) if m.dx is not None else m for m in marks]
                    revised = estimator.describe(shifted)
                    assert all(abs(row['adjusted'][m]-revised['adjusted'][m])<1e-8 for m in METRICS)
            simulated[r['role']].append(row)
    scores = {k:grade(rows) for k,rows in simulated.items()}
    result = dict(real=real,source=estimator.optical.DESK,digest=sha256(data.encode()).hexdigest(),
                  simulated=simulated,scores=scores,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in scores.items():
        print(k,v['n'],v['passed'],v.get('by'))


if __name__=='__main__':
    main()
