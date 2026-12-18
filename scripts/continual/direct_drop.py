"""CL434. Ablate specific table memories through uninterrupted drops."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import ball_effect_trials as trials
from .ball_effect_trials import policy,design,sim

ROOT = Path('artifacts/cl434_direct_drop')
ROLES = ('online','frozen','cold','shuffled','generic','hold','assisted')


def build(role,limits,arm,models,effects):
    if role=='hold':
        return lambda x,q: np.zeros(5)
    if role=='assisted':
        from . import achieved_drop as base
        with np.load(base.optical.DATA) as z:
            factor,_ = base.response.learn(z)
        return base.Player(arm,limits,factor,models['online']).step
    assert role in ROLES
    effect = np.array([[.5,.5],[-1.,1.]]) if role=='generic' else effects[int(role=='shuffled')]
    model = models['cold' if role=='cold' else 'online'][1]
    return policy.Player(arm,limits,model,effect,.14,learn=role!='frozen').step


def run(slot):
    start = process_time()
    base,arm,models,effects,profile,files = trials.setup(ROOT/'PROTOCOL.md')
    files.update(Path(m.__file__) for m in (base.response,base.actor,base.actor.motor))
    files.add(Path(__file__))
    code,i = trials.CASES[slot%2]
    case = design.Case(code,i,32810000+i)
    with ExitStack() as stack:
        a,b,guard = trials.worlds(stack,base,case,profile)
        pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
        for role in ROLES[slot//2::2]:
            players = [build(role,np.asarray(a.limits),arm,models,effects) for _ in range(2)]
            d = sim.evaluate(a,b,guard,case,*players,cap=180)
            print(slot,role,d['stats'],flush=True)
            base._write(ROOT/f'{role}-{slot%2}.json.gz',dict(case=asdict(case),record=d,role=role,pins=pins,
                        profile_sha256=base.digest(profile) if profile else None,
                        cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
