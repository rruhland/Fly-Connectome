"""CL446. A new mount and camera with intermittent feedback."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import mount_view_trials as trial,drop_bus as bus
from .mount_view_trials import prior,view,trials,sim,Load

ROOT = Path('artifacts/cl446_view_transfer')
CASES = [(-2.,'high'),(-2.,'right'),(4.,'high'),(4.,'left')]


def run(slot):
    start = process_time()
    base,arm,models,effect,profile,files = prior.prepare(ROOT/'PROTOCOL.md')
    from scripts.experimental import tt19_so101 as body
    files.update(Path(m.__file__) for m in (body,view,trial,bus,bus.pulses,bus.pulses.sensor))
    files.add(Path(__file__))
    case = Load('0000',0,32810000)
    twist,rig = CASES[slot]
    with ExitStack() as stack:
        with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(twist)):
            a,b,guard = trials.worlds(stack,base,case,profile,rig)
        stack.enter_context(patch.object(sim,'locate',prior.locate))
        limits = np.asarray(a.limits)
        result = trial.observe(a,arm,case)
        print(slot,rig,result,flush=True)
        pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
        for role in ('survey','original','hold'):
            def build():
                if role=='hold' or (role=='survey' and 'angle' not in result):
                    return lambda x,q:np.zeros(5)
                tool = view.Survey(arm,result['angle']) if role=='survey' else arm
                player = prior.skill.Player(tool,limits,models['online'][1],effect,True)
                return bus.Bus(player,limits,bus.CADENCES[0]).step
            d = sim.evaluate(a,b,guard,case,build(),build(),cap=180)
            print(slot,role,d['stats']['credited'],d['tape']['reason'],flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz',dict(case=asdict(case),record=d,role=role,
                        pins=pins,twist=twist,rig=rig,mass=1.5,survey=result,
                        profile_sha256=base.digest(profile) if profile else None,cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
