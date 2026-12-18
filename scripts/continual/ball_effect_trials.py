"""CL432 paired first rises on the SO-101 simulator only."""
from contextlib import ExitStack,closing
from dataclasses import asdict
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import ball_effect as policy,first_drop_sim as sim
from .first_drop_sim import design,drop_views

ROOT = Path('artifacts/cl432_ball_effect')
CASES = [('0000',0),('1111',2),('0000',1),('0000',2),('0000',3),('1111',0),('1111',1),('1111',4)]


def setup(protocol):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1063_bounce_replay as audit,tt1065_rotary_transfer as body
    from scripts.experimental import tt1064_clear_grasp as neck,tt1060_bounce_world as physics
    from scripts.experimental import tt1091_simultaneous_contact as witness
    from . import achieved_drop as base,visible_returns
    files = {protocol,Path(__file__),body.MODEL,base.optical.DATA}
    files.update(Path(m.__file__) for m in (sim,design,sim.drop_silhouette,drop_views,base,policy,visible_returns,
                 base.table,base.table.study,base.table.study.skill,base.w.world,base.w.detector,
                 witness,neck,audit,physics,body,base.optical,base.w.venue))
    arm = body.Arm()
    models = base.models(arm,files)
    with np.load(base.optical.DATA) as z:
        effects = [policy.fit(z,s) for s in (False,True)]
    profile = Path(os.environ['WRIST_PROFILE']) if os.getenv('WRIST_PROFILE') else None
    return base,arm,models,effects,profile,files


def worlds(stack,base,case,profile,rig='high'):
    from scripts.experimental import tt1063_bounce_replay as audit,tt1064_clear_grasp as neck
    with neck.longer_neck():
        guard = audit.audit_cad()
        a,b = [stack.enter_context(closing(
               base.w.world.WristWorld(view='hybrid',physics=case.condition()[0]))) for _ in range(2)]
    for world in (a,b):
        sim.install(world,profile)
        drop_views.configure(world,drop_views.RIGS[rig])
        assert not any(v['inside'] for v in audit.shell_vertices(guard,world.arena))
    stack.enter_context(patch.object(base.w.venue,'BALL_ORANGE',base.w.WHITE))
    return a,b,guard


def run(slot):
    start = process_time()
    base,arm,models,effects,profile,files = setup(ROOT/'PROTOCOL.md')
    code,i = CASES[slot%8]
    case = design.Case(code,i,32810000+i)
    with ExitStack() as stack:
        a,b,guard = worlds(stack,base,case,profile)
        records = {}
        for rise in ((9,21) if slot<8 else (9,21,0)):
            def build():
                if not rise:
                    return lambda x,q: np.zeros(5)
                return policy.Player(arm,np.asarray(a.limits),models['frozen'][1],
                                     effects[int(slot>=8)],rise/100).step
            d = sim.evaluate(a,b,guard,case,build(),build(),cap=36)
            actual = next((e['rise'] for e in d['tape']['events']
                           if e['kind']=='bounce' and e['index']==1),0.) if d['stats']['credited'] else 0.
            print(slot,rise,actual,d['stats'],flush=True)
            records[str(rise)] = dict(**d,actual=actual)
        pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
        base._write(ROOT/f'pair-{slot}.json.gz',dict(case=asdict(case),records=records,pins=pins,
                    profile_sha256=base.digest(profile) if profile else None,
                    effects=np.array(effects).tolist(),cpu=process_time()-start))


if __name__=='__main__':
    run(int(sys.argv[1]))
