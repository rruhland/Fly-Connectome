"""CL499. Independent releases for the CL497 frozen optical comparison."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import persistent_sight as experiment
from .persistent_sight import motor,learn

ROOT = Path('artifacts/cl499_optical_retest')
ROLES = ('frozen','online','cold','raw','hold')
SETTINGS = (
    (((.006,-.005,.238),(-.008,.011,0.)),
     dict(gain=.97,delay_steps=2,paddle_mass=1.28,damping=1.08,friction=1.03,mass=.96,drag=1.07)),
    (((-.005,.009,.247),(.009,-.004,0.)),
     dict(gain=1.04,delay_steps=3,paddle_mass=1.21,damping=.94,friction=.89,mass=1.07,drag=1.17)))


def build(mode,prior,base_make):
    if mode=='hold':
        return base_make('hold',None,None)
    return experiment.filtered(motor.Deferred(base_make('online',None,None)).step,learn.start(mode,prior))


def run(slot):
    from . import achieved_drop as base, impact_readout
    prior = learn.warm()
    study = motor.study
    case = study.Changed if slot else study.sim.design.Case
    release,physics = SETTINGS[slot]
    write,make = base._write,study.build
    def save(path,data):
        for f in (Path(__file__),learn.WARM,Path(learn.__file__),Path(learn.skill.__file__),
                  Path(impact_readout.__file__),Path(motor.__file__),Path(study.__file__),Path(experiment.__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path,data)
    with patch.multiple(study,ROOT=ROOT,ROLES=ROLES,build=lambda role,*a:build(role,prior,make)),patch.object(
            base,'_write',save),patch.multiple(case,start=lambda self:release,condition=lambda self:(physics,2)):
        study.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
