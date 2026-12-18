"""CL458. Cap setpoint changes and train on the actual quantized actions."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import async_views_trials as original
from .drop_bus import pulses,Bus

ROOT = Path('artifacts/cl458_issued_action')
ROLES = ('clip','issued')
STEPS = 8


def constrain(desired,previous,limits):
    stride,lo,hi = limits[:,:5]
    radius = np.minimum(STEPS*pulses.PERIOD,.8*stride)
    lower = np.ceil(np.maximum(lo,previous-radius)/pulses.PERIOD-1.e-10)
    upper = np.floor(np.minimum(hi,previous+radius)/pulses.PERIOD+1.e-10)
    if (lower>upper).any() or not np.isfinite([desired,previous]).all():
        raise ValueError('No feasible command')
    dest = pulses.PERIOD*np.clip(np.rint(desired/pulses.PERIOD),lower,upper)
    return (dest-previous)/stride,dest


class Limited(Bus):
    def __init__(self,instance,issued):
        super().__init__(instance.player,instance.limits,(2,))
        self.issued = issued

    def step(self,x,q):
        send = self.tick%2==0
        if send:
            self.sample = pulses.sensor.encoder(q)
            if not self.tick:
                self.sent = q.copy()
        self.player.step(x,self.sample)
        self.tick += 1
        u = np.zeros(5)
        if send:
            u,self.sent = constrain(self.player.ref,self.sent,self.limits)
            if self.issued:
                self.player.ref = self.sent.copy()
        if self.issued:
            self.player.model.recent[-1][3] = u
        return u


def run(slot):
    from . import achieved_drop as base
    restore = original.snapshot.restore
    mode = ('aligned','outside')[slot//2]
    write = base._write
    extra = [Path(m.__file__) for m in (sys.modules[__name__],original,pulses,pulses.sensor)]
    for role in ROLES:
        def initialize(*args,**kwargs):
            instance = restore(*args,**kwargs)
            return Limited(instance,role=='issued') if kwargs.get('slow') else instance
        def save(path,data):
            for f in extra:
                data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
            assert data['role']==mode
            data.update(feedback=role,steps=STEPS)
            write(ROOT/f'{role}-{slot}.json.gz',data)
            print(slot,mode,role,data['record']['stats']['credited'],flush=True)
        with (patch.object(original,'ROOT',ROOT),patch.object(original.vision,'ROLES',(mode,)),
              patch.object(original.snapshot,'restore',initialize),patch.object(base,'_write',save)):
            original.run(slot%2)


if __name__=='__main__':
    run(int(sys.argv[1]))
