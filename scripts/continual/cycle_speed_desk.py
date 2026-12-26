"""CL1429. Compare the periodic speed budget with previously published image estimates."""
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import process_time
import numpy as np
from . import cycle_speed as base, cycle_speed_check as check

ROOT = base.ROOT
FIRST = ROOT.parent/'cl1326_apparent_bounce/results.json'
LATER = ROOT.parent/'cl1370_repeat_loss/results.json'
TARGET = 11


def retained(samples,levels):
    rows = []
    for n,phase,speed in samples:
        up,down,rise = base.flight(n,phase)
        threshold = (up-speed)/(down+speed) if speed>.05 else np.inf
        rows.append((threshold,[speed-base.required(up,down,e) for e in levels]))
    threshold = min(x[0] for x in rows)
    return dict(threshold=float(threshold) if np.isfinite(threshold) else None,
                margin=np.max([x[1] for x in rows],0).tolist())


def check_one(run,r,archive,levels):
    p = np.array(r['params'])
    o = p[111:114]
    bias,a = check.angle(run,p)
    h = base.impulse(run,p)
    samples = []
    best = None
    for n in range(6,25):
        A,b,bounds = base.constraints(o,n,4)
        angles = base.fold(a,n)
        speed = base.fold(h,n)
        for phase in (range(22) if n==TARGET else [check.PHASE]):
            normal = np.array([np.roll(angles[phase],i,axis=0).ravel() for i in (-1,0,1)])
            limit = np.sin(np.radians(1.))
            system = (np.vstack([A,normal,-normal]),np.r_[b,np.full(3,limit-bias),np.full(3,limit+bias)],bounds)
            value,u = base.maximize(speed[phase],system,True)
            base.validate(u,o,4)
            samples.append((n,phase,value))
            margin = value-base.required(*base.flight(n,phase)[:2],.68)
            if phase==check.PHASE and (best is None or margin>best[0]):
                best = margin,n,u,value
    _,n,u,value = best
    nonlinear = base.inspect(run,p,u,check.PHASE,True,0.)
    limits = archive['arms']['extended']['limits']
    original = [(n,j,v) for n,q in enumerate(limits,6) for j,v in enumerate(q)]
    return dict(seed=r['seed'],all=retained(original,levels),
                height=retained([x for x in original if x[0]==TARGET],levels),
                combined=retained([x for x in samples if x[1]==check.PHASE],levels),
                combined_height=retained([x for x in samples if x[0]==TARGET],levels),
                selected=dict(n=n,value=value,nonlinear=nonlinear),samples=samples)


def main():
    t = process_time()
    first = json.loads(FIRST.read_text())['desk']
    estimates = json.loads(LATER.read_text())['stats']['desk']['40']
    assert len(first)==estimates['n']==8
    assert abs(float(np.median([x['view']['center'] for x in first]))-estimates['first'])<1e-10
    levels = [base.LEVELS[0],estimates['first'],estimates['later'],*base.LEVELS[1:]]
    records = json.loads((ROOT/'sensitivity.json').read_text())['rows']
    raw = {r['seed']:r for r in json.loads(base.STARTS.read_text())['rows']}
    with base.tracer() as run:
        rows = [check_one(run,raw[item['seed']],item,levels) for item in records]
    summary = {}
    for mode in ('all','height','combined','combined_height'):
        margins = np.array([r[mode]['margin'] for r in rows])
        summary[mode] = dict(passes=(margins>=0).sum(0).tolist(),
                             threshold=[r[mode]['threshold'] for r in rows],
                             median=np.median(margins,axis=0).tolist())
    files = [ROOT/'FOLLOWUP.md',ROOT/'sensitivity.json',Path(__file__),Path(base.__file__),Path(check.__file__),
             base.STARTS,base.CPP,FIRST,LATER]
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    out = dict(levels=levels,desk=estimates,rows=rows,summary=summary,
               cpu=process_time()-t+child.ru_utime+child.ru_stime,
               pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'desk.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(summary,out['cpu'])


if __name__=='__main__':
    main()
