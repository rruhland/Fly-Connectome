"""CL438. Predict missing feedback from previous simulated bus writes."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import portable_response_score as score,drop_bus as bus
from .drop_bus import prior,trials,design,sim,pulses
from .portable_response import Observer

ROOT = Path('artifacts/cl438_response_drop')
ROLES = ('whole','cold','table')


class Predict(bus.Bus):
    def __init__(self,player,limits,periods,weights,key):
        super().__init__(player,limits,periods)
        self.observer = Observer(*weights)
        self.key = key

    def step(self,x,q):
        if self.tick==self.next:
            self.observer.observe(pulses.PERIOD*np.rint(q/pulses.PERIOD))
        else:
            self.sample = self.observer.predict()[self.key]
        u = super().step(x,q)
        self.observer.advance(u*self.limits[0,:5])
        return u


def run(slot):
    start = process_time()
    base,arm,models,effects,profile,files = trials.setup(ROOT/'PROTOCOL.md')
    files.update(Path(m.__file__) for m in (bus,prior,pulses,pulses.sensor,score,score.mem))
    files.update((Path(__file__),score.TABLE))
    weights = score.mem.fit(score.training())
    code,i = trials.CASES[slot%2]
    case = design.Case(code,i,32810000+i)
    periods = bus.CADENCES[slot//2]
    with ExitStack() as stack:
        a,b,guard = trials.worlds(stack,base,case,profile)
        limits = np.asarray(a.limits)
        np.testing.assert_allclose(limits[0,:5],5.2/60)
        pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
        for role in ROLES:
            def build():
                motor = prior.build('online',limits,arm,models,effects).__self__
                return Predict(motor,limits,periods,weights,role).step
            d = sim.evaluate(a,b,guard,case,build(),build(),cap=180)
            q = np.array([r[1] for r in d['history']])
            speed = np.max(np.abs(np.rad2deg((q[3:]-q[:-3])*20)),axis=0)
            print(slot,role,d['stats']['credited'],max(speed),flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz',dict(case=asdict(case),record=d,
                        role=role,pins=pins,intervals=periods,peak50=speed.tolist(),
                        profile_sha256=base.digest(profile) if profile else None,cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
