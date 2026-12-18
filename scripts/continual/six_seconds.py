"""CL460. First-drop comparison with delayed staggered views and capped writes."""
from contextlib import ExitStack
from dataclasses import asdict
import os
from types import SimpleNamespace
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import issued_action as interface
from .issued_action import original as vision
from .async_views_trials import snapshot,sim,trials

ROOT = Path('artifacts/cl460_six_seconds')
ROLES = ('online','frozen','cold','hold','assisted')


class Changed(sim.design.Case):
    def start(self):
        return (-.008,.006,.24),(-.012,.006,0.)

    def condition(self):
        return dict(paddle_mass=1.33,gain=.91,delay_steps=3,friction=.84,
                    damping=1.19,mass=1.04,drag=1.12),1


def build(role,base,factor):
    if role=='hold':
        return lambda x,q:np.zeros(5)
    bus = snapshot.restore(slow=True,frozen=role=='frozen')
    p = bus.player
    if role=='cold':
        p.model = snapshot.achieved_motion.Policy(p.model.stride)
    if role=='assisted':
        bus.player = base.Player(p.arm,bus.limits,factor,('online',p.model))
    return interface.Limited(bus,False).step


def run(slot):
    sys.setrecursionlimit(6000)
    from . import achieved_drop as base
    from scripts.experimental import tt1063_bounce_replay as audit,tt1091_simultaneous_contact as witness
    start = process_time()
    profile = Path(os.environ['WRIST_PROFILE'])
    case = (sim.design.Case,Changed)[slot]('0000',0,32818000+slot)
    rig = ('high','shifted')[slot]
    files = {ROOT/'PROTOCOL.md',Path(__file__),snapshot.ROOT/'checkpoint.json',snapshot.ROOT/'table.npz',
             base.optical.DATA,Path(vision.vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (snapshot,snapshot.achieved_motion,snapshot.reciprocal,
                 snapshot.drop_bus,snapshot.reciprocal.body,interface,interface.pulses,interface.pulses.sensor,
                 vision,vision.vision,vision.vision.fast_white,sim,sim.design,trials,sim.drop_views,base,base.actor,
                 base.actor.motor,base.response,base.w.world,base.w.venue,audit,witness))
    with np.load(base.optical.DATA) as z:
        factor,_ = base.response.learn(z)
    pins = {str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files}
    with ExitStack() as stack:
        a,b,guard = trials.worlds(stack,base,case,profile,rig)
        for role in ROLES:
            cameras = vision.Cameras(a,'aligned')
            with patch.object(sim,'observe',cameras.observe):
                d = sim.evaluate(a,b,guard,case,cameras.wrap(SimpleNamespace(step=build(role,base,factor))),
                                 build(role,base,factor),cap=sim.design.CAP)
            del d['pair_sha256']
            d.update(capture_sha256=cameras.hash.hexdigest(),captures=cameras.samples)
            print(slot,role,d['stats']['credited'],d['stats']['ticks'],d['tape']['reason'],flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz',dict(case=asdict(case),record=d,role=role,
                 pins=pins,profile_sha256=base.digest(profile),rig=rig,twist=0.,
                 release=case.start(),condition=case.condition(),cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
