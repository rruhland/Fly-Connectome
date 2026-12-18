"""CL435. Sample and hold simulated encoder reads and quantized position writes."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import direct_drop as prior,pulse_feedback as pulses
from .direct_drop import trials,design,sim

ROOT = Path('artifacts/cl435_drop_bus')
CADENCES = ((2,),(2,2,3,2,1))


class Bus:
    def __init__(self,player,limits,intervals):
        self.player = player
        self.limits = limits
        self.intervals = intervals
        self.tick = self.next = self.index = 0

    def step(self,x,q):
        send = self.tick==self.next
        if send:
            self.sample = pulses.PERIOD*np.rint(q/pulses.PERIOD)
            if self.tick==0:
                # The actuator starts at its unquantized physical position.
                self.sent = q.copy()
            self.next += self.intervals[self.index%len(self.intervals)]
            self.index += 1
        self.player.step(x,self.sample)
        self.tick += 1
        if not send:
            return np.zeros(5)
        requested = (self.player.ref-self.sent)/self.limits[0,:5]
        u,self.sent = pulses.issue(requested,self.sent,self.limits)
        return u


def run(slot):
    start = process_time()
    base,arm,models,effects,profile,files = trials.setup(ROOT/'PROTOCOL.md')
    files.update(Path(m.__file__) for m in (prior,pulses,pulses.sensor))
    files.add(Path(__file__))
    code,i = trials.CASES[slot%2]
    case = design.Case(code,i,32810000+i)
    periods = CADENCES[(slot//2)%2]
    with ExitStack() as stack:
        a,b,guard = trials.worlds(stack,base,case,profile)
        limits = np.asarray(a.limits)
        pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
        for role in (('online',) if slot<4 else ('frozen','cold')):
            def build():
                motor = prior.build(role,limits,arm,models,effects).__self__
                return Bus(motor,limits,periods).step
            d = sim.evaluate(a,b,guard,case,build(),build(),cap=180)
            q = np.array([r[1] for r in d['history']])
            speed = np.max(np.abs(np.rad2deg((q[3:]-q[:-3])*20)),axis=0)
            print(slot,role,d['stats'],speed,flush=True)
            base._write(ROOT/f'{role}-{slot%4}.json.gz',dict(case=asdict(case),record=d,
                        role=role,pins=pins,intervals=periods,peak50=speed.tolist(),
                        profile_sha256=base.digest(profile) if profile else None,cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
