"""CL444. Native first drops, including matched slow bus comparisons."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import reciprocal_trials as before,repeat_gain as skill,drop_bus as bus
from .reciprocal_trials import sim,design,trials

ROOT = Path('artifacts/cl444_repeat_gain')
CASES = [0,1,2,6,0,1]


def run(slot):
    start = process_time()
    base,arm,models,effect,profile,files = before.prepare(ROOT/'PROTOCOL.md')
    files.update(Path(m.__file__) for m in (bus,bus.pulses,bus.pulses.sensor,skill))
    files.add(Path(__file__))
    code,i = trials.CASES[CASES[slot]]
    case = design.Case(code,i,32810000+i)
    with ExitStack() as stack:
        a,b,guard = trials.worlds(stack,base,case,profile)
        stack.enter_context(patch.object(sim,'locate',before.locate))
        limits = np.asarray(a.limits)
        pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
        for role in ('adapt','double','reverse' if slot<2 else 'unchanged'):
            def build():
                args = (arm,limits,models['online'][1],effect,True)
                p = before.skill.Player(*args) if role=='unchanged' else skill.Player(*args,role=role)
                act = bus.Bus(p,limits,bus.CADENCES[1]) if slot>=4 else p
                return p,act.step
            p,act = build()
            other,repeat = build()
            d = sim.evaluate(a,b,guard,case,act,repeat,cap=180)
            writes = getattr(p,'writes',[])
            assert writes==getattr(other,'writes',[])
            heights = [e['rise'] for e in d['tape']['events'] if e['kind']=='bounce']
            print(slot,role,d['stats']['credited'],np.round(heights[:8],3),flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz',dict(case=asdict(case),record=d,role=role,pins=pins,
                        profile_sha256=base.digest(profile) if profile else None,irregular=slot>=4,
                        writes=writes,effect=effect.tolist(),cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
