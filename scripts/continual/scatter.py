"""CL505. Exact benchmark release geometry with CL494 timing and CL460 motors."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import deferred_read as delayed
from .deferred_read import study

ROOT = Path('artifacts/cl505_scatter')
ROLES = study.ROLES
Case = study.sim.design.Case


def condition(slot):
    if not 0<=slot<8:
        raise ValueError(slot)
    case = (Case,study.Changed)[slot//4]('0000',1+slot%4,32818000+slot//4)
    return Case.start(case),(case.condition()[0],2)


def run(slot,root=ROOT,roles=ROLES,transform=None,extra=()):
    from . import achieved_drop as base
    write,make = base._write,study.build
    case = (Case,study.Changed)[slot//4]
    release,physics = condition(slot)
    def build(role,*args):
        p = make(role,*args) if transform is None else transform(role,make,*args)
        return delayed.Deferred(p).step
    def save(path,data):
        for f in (Path(__file__),Path(delayed.__file__),*extra):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        data['release_index'] = 1+slot%4
        write(root/f"{data['role']}-{slot}.json.gz",data)
    with patch.multiple(study,ROOT=root,ROLES=roles,build=build),patch.object(
            base,'_write',save),patch.multiple(case,start=lambda self:release,condition=lambda self:physics):
        study.run(slot//4)


if __name__=='__main__':
    run(int(sys.argv[1]))
