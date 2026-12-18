"""CL456. New first observations and prospective transfers at two tilt magnitudes."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import contact_transfer as study
from .contact_transfer import lesson,prior,trials,sim,Load,infer

ROOT = Path('artifacts/cl456_amount')
ANGLES = (1.25,-1.25,float(np.rad2deg(.11)),float(-np.rad2deg(.11)))


class Source(Load):
    def start(self):
        return (0.,0.,.20),(0.,0.,0.)

    def condition(self):
        return dict(paddle_mass=1.25),1


class Target(Load):
    def start(self):
        return (-.009,.006,.22),(-.016,.008,0.)

    def condition(self):
        return dict(paddle_mass=1.4,gain=.92,delay_steps=3,damping=1.1),1


def run(slot):
    sys.setrecursionlimit(6000)
    start = process_time()
    from scripts.experimental import tt19_so101 as body
    from . import achieved_drop as base
    profile = Path(os.environ['WRIST_PROFILE'])
    twist = ANGLES[slot]
    files = {ROOT/'PROTOCOL.md',Path(__file__),infer.snapshot.ROOT/'checkpoint.json',
             infer.snapshot.ROOT/'table.npz',Path(prior.prior.fast.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (study,infer,infer.snapshot,study.action,prior,lesson,
             trials,sim,prior.view,body,infer.reciprocal,prior.prior,prior.prior.fast,base.w.world))
    for kind,rig,roles in ((Source,'high',['donor']),(Target,'right',['carry','sign','reset'])):
        case = kind('0000',0,32813000)
        with ExitStack() as stack:
            with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(twist)):
                a,b,guard = trials.worlds(stack,base,case,profile,rig)
            stack.enter_context(patch.object(sim,'locate',prior.prior.locate))
            pins = {str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files}
            for role in roles:
                if role=='donor':
                    drivers = [infer.attach(False)[0] for _ in range(2)]
                elif role=='sign':
                    drivers = [study.receiver('carry',3.*np.sign(theta),0) for _ in range(2)]
                else:
                    drivers = [study.receiver(role,theta,0) for _ in range(2)]
                d = sim.evaluate(a,b,guard,case,*(driver.step for driver in drivers),cap=42 if role=='donor' else 180)
                if role=='donor':
                    signal = drivers[0].signal
                    assert signal==drivers[1].signal
                    theta = float((signal or {}).get('degrees') or 0.)
                print(slot,role,theta,d['stats']['credited'],d['tape']['reason'],flush=True)
                path = ROOT/f'{role}-{slot}.json.gz'
                base._write(path,dict(case=asdict(case),record=d,role=role,pins=pins,
                     twist=twist,rig=rig,signal=signal,release=case.start(),condition=case.condition(),
                     profile_sha256=base.digest(profile),cpu=process_time()-start))
                if role=='donor':
                    files.add(path)
                start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
