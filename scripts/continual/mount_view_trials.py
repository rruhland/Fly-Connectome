"""CL445. Simulated calibration before releasing the ball."""
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import reciprocal_trials as prior,mount_view as view
from .reciprocal_trials import trials,design,sim

ROOT = Path('artifacts/cl445_mount_view')
ANGLES = [0.,-3.,3.]


class Load(design.Case):
    def condition(self):
        return dict(paddle_mass=1.5),1


def observe(a,arm,case):
    a.reset(case.seed)
    q = a.arena.joints[:5].copy()
    rgb = a.rgb()['left']
    fit = view.measure(rgb,a._lenses['left'],q,arm)
    if fit is None:
        return dict(passed=False,failed='silhouette')
    actual = a.arena.data.geom('learner_racket').xmat.reshape(3,3)[:,2]
    def error(angle):
        axis = view.Survey(arm,angle).pose(q)[0,3:]
        return float(np.rad2deg(np.arccos(np.clip(abs(axis@actual),0.,1.))))
    return dict(angle=fit[0],residual=fit[1],before=error(0.),after=error(fit[0]),
                q=q.tolist(),image_sha256=sha256(rgb.tobytes()).hexdigest())


def run(slot):
    start = process_time()
    base,arm,models,effect,profile,files = prior.prepare(ROOT/'PROTOCOL.md')
    from scripts.experimental import tt19_so101 as body
    files.update((Path(__file__),Path(view.__file__),Path(body.__file__)))
    case = Load('0000',0,32810000)
    indices = range(3) if slot==0 else [slot-1]
    rows = []
    for i in indices:
        with ExitStack() as stack:
            with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(ANGLES[i])):
                a,b,guard = trials.worlds(stack,base,case,profile)
            stack.enter_context(patch.object(sim,'locate',prior.locate))
            data = observe(a,arm,case)
            print(i,data,flush=True)
            rows.append(data)
            if slot:
                path = ROOT/'survey.json'
                report = base._read(path)
                assert report['passed'] and data==report['rows'][i]
                files.add(path)
                pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
                for role in ('survey','original','hold'):
                    def build():
                        if role=='hold':
                            return lambda x,q:np.zeros(5)
                        tool = view.Survey(arm,data['angle']) if role=='survey' else arm
                        return prior.skill.Player(tool,np.asarray(a.limits),models['online'][1],effect,True).step
                    d = sim.evaluate(a,b,guard,case,build(),build(),cap=180)
                    print(slot,role,d['stats']['credited'],d['tape']['reason'],flush=True)
                    base._write(ROOT/f'{role}-{i}.json.gz',dict(case=asdict(case),record=d,role=role,
                                pins=pins,twist=ANGLES[i],mass=1.5,profile_sha256=base.digest(profile)
                                if profile else None,cpu=process_time()-start))
                    start = process_time()
    if not slot:
        passed = all(r.get('after',99)<1. and (not i or r['after']<r['before']) for i,r in enumerate(rows))
        pins = {str(p.resolve().relative_to(Path.cwd())):base.digest(p) for p in files}
        base._write(ROOT/'survey.json',dict(rows=rows,passed=passed,twist=ANGLES,pins=pins,
                    mass=1.5,profile_sha256=base.digest(profile) if profile else None,cpu=process_time()-start))


if __name__=='__main__':
    run(int(sys.argv[1]))
