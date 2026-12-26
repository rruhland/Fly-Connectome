"""CL1429. Boundary and apparatus sensitivity after the first, shorter screen."""
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import process_time
import numpy as np
from . import cycle_speed as base

ROOT = base.ROOT
PHASE = 20
assert base.CLOCK[PHASE] == .96


def angle(run,p):
    """Static bias and impulse of normal's along-handle component."""
    p = p.copy()
    p[106] = 0
    u = np.tile(p[110:115],(7,base.WARM,1))
    u[:3,0,1:4] += .05*np.eye(3)
    u[3:6,0,1:4] -= .05*np.eye(3)
    y = run(p,u)[:,:,:,1]
    return float(y[-1,-1,PHASE]),((y[:3]-y[3:6])/.1).transpose(1,2,0)


def measure(run,p0,mode):
    p = p0.copy()
    if mode=='rigid':
        p[[130,135]] = 0
    elif mode=='swapped':
        p[31:58] = p[31:58].reshape(3,9)[[1,0,2]].ravel()
    elif mode=='level':
        bias,normal = angle(run,p)
    o = p[111:114]
    h = base.impulse(run,p)
    rows = []
    best = None
    for n in range(6,25):
        system = base.constraints(o,n,8)
        if mode=='level':
            A,b,bounds = system
            a = base.fold(normal,n)[PHASE].ravel()
            rhs = np.sin(np.radians(1.))
            system = np.vstack([A,a,-a]),np.r_[b,rhs-bias,rhs+bias],bounds
        matrix = base.fold(h,n)
        for phase in (range(22) if mode=='extended' else [PHASE]):
            speed,u = base.maximize(matrix[phase],system,False)
            base.validate(u,o,8)
            up,down,_ = base.flight(n,phase)
            margin = [speed-base.required(up,down,e) for e in base.LEVELS]
            threshold = (up-speed)/(down+speed) if speed>.05 else None
            row = dict(n=n,phase=phase,speed=speed,threshold=threshold,margin=margin)
            rows.append(row)
            if best is None or margin[1]>best[0]['margin'][1]:
                best = row,u
    chosen,u = best
    checks = base.inspect(run,p,u,chosen['phase'],False,0.)
    return dict(choice=chosen,margin=np.max([a['margin'] for a in rows],0).tolist(),
                threshold=min(a['threshold'] for a in rows if a['threshold'] is not None),
                limits=np.array([a['speed'] for a in rows]).reshape(19,-1).tolist(),
                nonlinear=checks)


def main():
    t = process_time()
    files = [ROOT/'results.json',ROOT/'FOLLOWUP.md',Path(__file__),Path(base.__file__),base.STARTS,base.CPP]
    d = json.loads(files[0].read_text())
    raw = {r['seed']:r for r in json.loads(base.STARTS.read_text())['rows']}
    rows = []
    with base.tracer() as run:
        for item in d['rows']:
            seed = item['seed']
            p = np.array(raw[seed]['params'])
            arms = {mode:measure(run,p,mode) for mode in ('extended','level','rigid','swapped')}
            np.testing.assert_allclose(arms['extended']['limits'][:7],
                                       item['conditions']['periodic']['limits'],atol=1e-9)
            rows.append(dict(seed=seed,arms=arms))
            print(seed,[(k,a['choice']['n'],round(a['margin'][1],3),round(a['threshold'],3))
                        for k,a in arms.items()],flush=True)
    summary = {}
    for mode in rows[0]['arms']:
        vals = [r['arms'][mode] for r in rows]
        summary[mode] = dict(passes=(np.array([q['margin'] for q in vals])>=0).sum(0).tolist(),
                             threshold=float(np.median([q['threshold'] for q in vals])))
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = dict(rows=rows,summary=summary,cpu=process_time()-t+child.ru_utime+child.ru_stime,
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'sensitivity.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(summary,result['cpu'])


if __name__=='__main__':
    main()
