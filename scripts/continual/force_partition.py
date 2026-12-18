"""CL503. Estimate the velocity-independent part of vertical acceleration."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import fall_memory_trials as trial,fall_memory as original

ROOT = Path('artifacts/cl503_force_partition')
ROLES = ('online','frozen','cold','pooled')


class Field(original.Fall):
    def __init__(self,drag=True):
        super().__init__(learn=False)
        self.drag = drag
        self.gram = np.eye(2)*1.e-6
        self.rhs = np.zeros(2)
        self.write = True

    @property
    def parameters(self):
        return np.linalg.solve(self.gram,self.rhs)

    @property
    def acceleration(self):
        return float(self.parameters[0])

    def observe(self,tick,x):
        super().observe(tick,x)
        if not self.write or x is None or len(self.recent)<5:
            return
        a,b,c = (self.recent[j][1][:3] for j in (-5,-3,-1))
        v,w = (b-a)*15,(c-b)*15
        center = (v+w)/2
        acceleration = (w-v)*15
        design = np.zeros((3,2))
        design[2,0] = 1.
        if self.drag:
            design[:,1] = -np.linalg.norm(center)*center
        error = acceleration-design@self.parameters
        motion = (v@v+w@w)/2
        weight = motion/(motion+.25**2)/(1.+error@error/3.**2)
        self.gram += weight*(design.T@design)
        self.rhs += weight*(design.T@acceleration)
        self.n += 1
        if self.first is None:
            self.first = tick,self.acceleration


def fit(games):
    models = Field(),Field(False)
    for g in games:
        for p in g['points']:
            for model in models:
                model.recent.clear()
                for t,(_,x,*_) in enumerate(p['obs'][::2]):
                    model.observe(2*t,x)
    return models


def initialize(role,prior):
    if role not in ROLES:
        raise ValueError(role)
    model = Field(role!='pooled')
    if role!='cold':
        src = prior[int(role=='pooled')]
        scale = 8./src.gram[0,0]
        model.gram = src.gram*scale
        model.rhs = src.rhs*scale
        model.write = role!='frozen'
    return model


def player(role,prior):
    model = initialize(role,prior)
    bus = trial.study.snapshot.restore(slow=True)
    bus.player.flight = model
    return trial.motor.Deferred(trial.study.interface.Limited(bus,False).step).step,model


def run(slot):
    from . import achieved_drop as base
    study = trial.study
    prior = fit(trial.learn.collection(trial.learn.WARM))
    print('fit',slot,prior[0].n,[m.parameters.tolist() for m in prior],flush=True)
    case = study.Changed if slot%2 else study.sim.design.Case
    start = case.start
    if slot>=2:
        release,physics = trial.changes.SETTINGS[slot-2]
        start = lambda self:release
    else:
        physics = case('0000',0,32818000+slot).condition()[0]
    write = base._write
    def save(path,data):
        for f in (ROOT/'PROTOCOL.md',Path(__file__),Path(original.__file__),Path(trial.__file__),
                  trial.learn.WARM,Path(trial.learn.__file__),Path(trial.changes.__file__),Path(trial.motor.__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(ROOT/f"{data['role']}-{slot}.json.gz",data)
    with patch.multiple(study,ROOT=ROOT,ROLES=ROLES,build=lambda role,*a:player(role,prior)[0]),patch.object(
            base,'_write',save),patch.multiple(case,start=start,condition=lambda self:(physics,2)):
        study.run(slot%2)


if __name__=='__main__':
    run(int(sys.argv[1]))
