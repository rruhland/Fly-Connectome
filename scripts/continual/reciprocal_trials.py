"""CL442. Reuse CL434's native two-camera protocol and deployed table snapshot."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import reciprocal as skill,fast_white as fast,ball_effect_trials as trials
from .ball_effect_trials import sim,design

ROOT = Path('artifacts/cl442_reciprocal')
ROLES = ('online','frozen','cold')


def locate(world,frames):
    return fast.read((world._lenses['left'],world._wrist.at(world.arena.joints)),
                     (frames['left'],frames['wrist']))


def prepare(protocol):
    base,arm,models,_,profile,files = trials.setup(protocol)
    files.update((Path(__file__),Path(fast.__file__),Path(fast.__file__).with_suffix('.cpp'),
                  Path(skill.__file__)))
    with np.load(base.optical.DATA) as z:
        effect = skill.fit(z)
    return base,arm,models,effect,profile,files


def run(slot):
    start = process_time()
    base,arm,models,effect,profile,files = prepare(ROOT/'PROTOCOL.md')
    code,i = trials.CASES[slot]
    case = design.Case(code,i,32810000+i)
    with ExitStack() as stack:
        a,b,guard = trials.worlds(stack,base,case,profile)
        stack.enter_context(patch.object(sim,'locate',locate))
        pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
        for role in ROLES:
            players = [skill.Player(arm,np.asarray(a.limits),models[role][1],effect,role!='frozen')
                       for _ in range(2)]
            d = sim.evaluate(a,b,guard,case,*(p.step for p in players),cap=180)
            print(slot,role,effect.ravel(),d['stats']['credited'],d['tape']['reason'],flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz',dict(case=asdict(case),record=d,role=role,pins=pins,
                        profile_sha256=base.digest(profile) if profile else None,
                        effect=effect.tolist(),cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
