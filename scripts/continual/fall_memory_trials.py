"""CL500. Native first drops with observed vertical acceleration."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import fall_memory as skill, optical_retest as changes
from .optical_retest import learn,motor

ROOT = Path('artifacts/cl500_fall_memory')
ROLES = ('online','frozen','cold')
study = motor.study


def player(role,prior):
    if role not in ROLES:
        raise ValueError(role)
    model = skill.Fall(() if role=='cold' else prior.samples,role!='frozen')
    bus = study.snapshot.restore(slow=True)
    bus.player.flight = model
    return motor.Deferred(study.interface.Limited(bus,False).step).step,model


def run(slot):
    from . import achieved_drop as base
    prior = skill.fit(learn.collection(learn.WARM))
    print('fit',slot,prior.n,prior.acceleration,flush=True)
    case = study.Changed if slot%2 else study.sim.design.Case
    start,condition = case.start,case.condition
    if slot>=2:
        release,physics = changes.SETTINGS[slot-2]
        start = lambda self:release
    else:
        physics = condition(case('0000',0,32818000+slot))[0]
    write = base._write
    def save(path,data):
        for f in (ROOT/'PROTOCOL.md',Path(__file__),learn.WARM,Path(learn.__file__),Path(skill.__file__),
                  Path(changes.__file__),Path(motor.__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(ROOT/f"{data['role']}-{slot}.json.gz",data)
    with patch.multiple(study,ROOT=ROOT,ROLES=ROLES,build=lambda role,*a:player(role,prior)[0]),patch.object(
            base,'_write',save),patch.multiple(case,start=start,condition=lambda self:(physics,2)):
        study.run(slot%2)


if __name__=='__main__':
    run(int(sys.argv[1]))
