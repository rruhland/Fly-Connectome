"""CL504. Bypass table flight filtering using recorded simultaneous triangulation."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import force_partition as field
from .force_partition import trial

ROOT = Path('artifacts/cl504_unfiltered_field')
SOURCE = Path('artifacts/tt37/visual-observations-development.npz')
HELD = SOURCE.with_name('visual-observations-held.npz')
ROLES = ('online','frozen')


def sequences(records):
    if records.ndim!=2 or records.shape[1]!=4:
        raise ValueError('Only timestamp and 3D position required')
    previous = None
    for row in records:
        t = round(row[0]*60)
        if t<0 or t%2 or abs(t/60-row[0])>1.e-6:
            raise ValueError('Expected regular 30 Hz time stamps')
        if t==0:
            previous = None
            yield None
        if not np.isfinite(row[1:]).all():
            previous = None
            continue
        if previous is not None and t==previous[0]+2:
            yield t,np.r_[row[1:],30*(row[1:]-previous[1])]
        previous = t,row[1:].copy()


def positions(path,filtered=False):
    with np.load(path,allow_pickle=False) as z:
        return z['sensor'][:,[0,4,5,6] if filtered else [0,1,2,3]]


def fit(filtered=False):
    models = field.Field(),field.Field(False)
    for frame in sequences(positions(SOURCE,filtered)):
        for model in models:
            if frame is None:
                model.recent.clear()
            else:
                model.observe(*frame)
    return models


def run(slot):
    from . import achieved_drop as base
    prior = fit()
    print(slot,prior[0].parameters,prior[0].n,flush=True)
    study = trial.study
    case = study.Changed if slot%2 else study.sim.design.Case
    start = case.start
    if slot>=2:
        release,physics = trial.changes.SETTINGS[slot-2]
        start = lambda self:release
    else:
        physics = case('0000',0,32818000+slot).condition()[0]
    write = base._write
    def save(path,data):
        for f in (ROOT/'PROTOCOL.md',Path(__file__),Path(field.original.__file__),Path(trial.__file__),
                  SOURCE,Path(field.__file__),Path(trial.changes.__file__),Path(trial.motor.__file__),
                  Path('scripts/experimental/tt37_optical_trace.py')):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(ROOT/f"{data['role']}-{slot}.json.gz",data)
    with patch.multiple(study,ROOT=ROOT,ROLES=ROLES,build=lambda role,*a:field.player(role,prior)[0]),patch.object(
            base,'_write',save),patch.multiple(case,start=start,condition=lambda self:(physics,2)):
        study.run(slot%2)


if __name__=='__main__':
    run(int(sys.argv[1]))
