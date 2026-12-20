"""CL676. Learn a location and apparent size to reject from a blank frame."""
from contextlib import ExitStack
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import opposite_view as source
from .opposite_view import trial,stream,worker,digest,condition,omitted,build,ROLES,RIGS,panel

ROOT = Path('artifacts/cl676_background_memory')
SCREEN = ROOT/'screen.json'
fit = panel.fit
vision = fit.detect


def observe(ball):
    return None if ball is None else [*map(float,ball.center),float(ball.radius)]


def reject(memory,ball):
    if memory is None or ball is None:
        return ball
    r = memory[2]
    if .5*r<=ball.radius<=2*r and np.linalg.norm(ball.center-memory[:2])<=r:
        return None
    return ball


def survey():
    from . import achieved_drop as base
    from scripts.experimental import tt19_so101 as arm,tt1060_bounce_world as env
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',source.SCREEN,Path(__file__)}
    study = fit.study
    files.update(Path(m.__file__) for m in (source,trial,panel,fit,vision,study,study.sim,study.trials,
                  study.sim.drop_views,base,arm,env))
    profile = Path(os.environ['WRIST_PROFILE'])
    assert digest(profile)==worker._read(panel.prior.ROOT/'intact-0.json.gz')['profile_sha256']
    earlier = worker._read(source.SCREEN)
    assert not earlier['passed'] and all(digest(k)==v for k,v in earlier['pins'].items())
    delta = earlier['delta']
    checks = []
    for i in (None,0,2):
        tag,roll,(_,params) = condition(i or 0)
        case = study.sim.design.Case('0000',0,32818000)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(study.sim.drop_views.RIGS,{tag:fit.adjusted(RIGS[0],delta)}))
            stack.enter_context(patch.object(type(case),'condition',lambda _:params))
            with patch.object(arm,'_BLADE_TWIST',arm._BLADE_TWIST+np.deg2rad(roll if i is not None else 0.)):
                world,_,_ = study.trials.worlds(stack,base,case,profile,tag)

            def pair(offset):
                def place():
                    world.arena.ball[:] = env.CENTER+offset
                    world.arena.velocity[:] = 0.
                with patch.object(world.arena,'_opening',place):
                    world.reset(case.seed)
                images = world.rgb()
                return [vision.sight(images[k]) for k in ('left','wrist')]

            outer,wrist = pair((6.,6.,6.))
            if i is None:
                memory = observe(outer)
                continue
            blank = reject(memory,outer) is not None or wrist is not None
            errors = []
            for x,y in ((0.,0.),*fit.OFFSETS):
                for z in fit.HEIGHTS:
                    a,b = pair((x,y,z))
                    a = reject(memory,a)
                    xyz = None
                    if a is not None and b is not None:
                        q = np.array(world.arena.joints)
                        xyz = vision.intersect(vision.ray(world._lenses['left'],a),vision.ray(world._wrist.at(q),b))
                    errors.append(None if xyz is None else float(np.linalg.norm(xyz-env.CENTER-[x,y,z])))
            checks.append(dict(blank=blank,raw=observe(outer),errors=errors))
    passed = all(r['raw'] and not r['blank'] and None not in r['errors'] and max(r['errors'])<=.008 for r in checks)
    print(checks,passed,flush=True)
    worker._write(SCREEN,dict(rows=checks,passed=passed,memory=memory,delta=delta,cpu=process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


class Filtered(stream.Cameras):
    def __init__(self,*args):
        super().__init__(*args)
        self.negative = worker._read(SCREEN)['memory']

    def capture(self,frames,stream,t):
        ball = super().capture(frames,stream,t)
        if stream=='left':
            ball = self.detection = reject(self.negative,ball)
        return ball


def run(i):
    with patch.multiple(source,ROOT=ROOT,SCREEN=SCREEN),patch.object(stream,'Cameras',Filtered):
        source.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    i = int(sys.argv[1])
    survey() if i<0 else run(i)
