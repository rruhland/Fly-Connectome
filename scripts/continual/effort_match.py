"""CL631. Separate average effort and sensitivity to each new approach."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import drop_components as prior
from .drop_components import start,trial,source
from .drop_feedback import worker,digest

ROOT = Path('artifacts/cl631_effort_match')
FIT = ROOT/'calibration.json'
ROLES = ('aligned','half','constant','reflect','first')
RIGS = (trial.rig((-.42,-.36,.56),55.,(3,-3,2),(6,-5,3),.96),
        trial.rig((.405,-.39,.54),54.,(-2,-3,-2),(5,-5,-2),.965))


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    rig,k = divmod(i,2)
    sign = (2*rig-1)*(2*k-1)
    release = ((sign*.008,(.005,-.006)[k],(.211,.299)[k]),
               (-sign*.034,(-.021,.026)[k],(.035,-.055)[k]))
    cfg = dict(damping=(1.17,.83)[k^rig],paddle_mass=(1.16,1.2)[rig],
               mass=(1.012,.977)[k],gain=(.956,.967)[k^rig],delay_steps=(3,4)[k^rig],
               drag=(1.064,.938)[rig],friction=(.92,1.09)[k])
    return ('high','shifted')[rig],sign*(.92,1.08)[rig],(release,(cfg,2))


def speed(role,x,first,fit):
    if role=='half':
        return x
    if role=='first':
        return first
    if role=='constant':
        return fit['rms']
    if role=='reflect':
        return max(0.,2.*fit['mean']-x)
    raise ValueError(role)


def install(p,role,fit):
    original = p.read
    p.drive_log = []
    def read(q):
        x = float(-p.cue[0]@p.axis)
        first = p.drive_log[0][1] if p.drive_log else x
        y = speed(role,x,first,fit)
        p.drive_log.append([p.tick,x,y])
        if role=='half' or x==y:
            return original(q)
        # Preserve tangential cue and all other state between successive reads.
        old = p.cue
        p.cue = old+(x-y)*p.axis
        try:
            return original(q)
        finally:
            p.cue = old
    p.read = read


def transform(survey,role,make,*args):
    assert role in ROLES
    if role=='aligned':
        return trial.transform(survey,role,make,*args)
    step = trial.transform(survey,'half',make,*args)
    fit = worker._read(FIT) if role in ('reflect','constant') else None
    install(step.__self__.player,role,fit)
    return step


def calibrate():
    from . import achieved_drop as base, drop_components_score as audit
    files = {Path(__file__),ROOT/'PROTOCOL.md',prior.ROOT/'results.json',source.split.DATA,
             *(Path(m.__file__) for m in (prior,trial,base,base.response,audit,audit.check.audit,audit.grader))}
    with np.load(source.split.DATA) as data:
        factor,_ = base.response.learn(data)
    records = []
    for i in range(4):
        path = prior.ROOT/f'half-{i}.json.gz'
        files.add(path)
        d,s = audit.check.audit.load(path)
        def capture(k,make,*args):
            step = transform(d['survey'],k,make,base,factor)
            records.append(step.__self__.player.drive_log)
            return step
        audit.grader.diagnostic(d,s,'half',capture)
    x = np.array([v[1] for seq in records for v in seq])
    fit = dict(mean=float(x.mean()),rms=float(np.sqrt(np.mean(x*x))),n=len(x))
    print(fit,x.min(),x.max(),flush=True)
    for role in ('constant','reflect'):
        y = np.array([speed(role,v,x[0],fit) for v in x])
        np.testing.assert_allclose(np.mean(y*y),fit['rms']**2,atol=1.e-12,rtol=0.)
    worker._write(FIT,dict(**fit,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


def run(i):
    deps = (Path(__file__),ROOT/'PROTOCOL.md',FIT,source.split.DATA,Path(trial.__file__),Path(prior.__file__))
    with patch.object(start,'Range',trial.camera):
        start.run(ROOT,i,RIGS,condition,ROLES,transform,deps)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    i = int(sys.argv[1])
    calibrate() if i<0 else run(i)
