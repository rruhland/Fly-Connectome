"""CL554. Cross independent changes without revealing settings to the motor."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import drift_bias as prior, mount_view as mount
from .drift_bias import job, views, split, reflex
from .wrist_exchange import study

ROOT = Path('artifacts/cl554_cause_grid')
RELEASE = ((.002,-.004,.252),(-.016,.018,-.02))
CAP = 96


def condition(k):
    if k not in range(16):
        raise ValueError(k)
    rig,roll,lag,friction = map(int,f'{k:04b}')
    params = dict(paddle_mass=1.15,delay_steps=(1,5)[lag],friction=(.7,1.4)[friction])
    return ('high','shifted')[rig],(-.6,.6)[roll],(RELEASE,(params,2))


def run(k):
    from scripts.experimental import tt19_so101 as body
    from . import achieved_drop as base
    rig,angle,settings = condition(k)
    setup = study.trials.worlds
    write = base._write
    report = {}
    def worlds(stack,source,case,profile,name):
        assert name==rig
        with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(angle)):
            a,b,guard = setup(stack,source,case,profile,name)
        a.reset(case.seed)
        q = job.sensor.encoder(a.arena.joints[:5].copy())
        rgb = a.rgb()['left']
        fit = mount.measure(rgb,a._lenses['left'],q,study.snapshot.restore().arm)
        report.update(visible=fit,q=q.tolist())
        return a,b,guard
    def save(path,d):
        write(ROOT/f'case-{k}.json.gz',dict(d,twist=angle,survey=report))
    with (patch.object(study.trials,'worlds',worlds),patch.object(study.sim.design,'CAP',CAP),
          patch.dict(views.RIGS,dict(zip(('high','shifted'),prior.RIGS))),
          patch.object(job.prior,'condition',lambda _:settings),patch.object(base,'_write',save)):
        job.run((k//8)*2,ROOT,('baseline',),prior.transform,(
            Path(__file__),Path(body.__file__),Path(prior.__file__),Path(mount.__file__),
            Path(views.__file__),Path(split.__file__),Path(reflex.__file__),split.DATA))


if __name__=='__main__':
    for k in range(int(sys.argv[1]),16,4):
        run(k)
