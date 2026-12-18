"""CL449. Native, staggered RGB frames. No device access."""
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import async_views as vision,mount_view_trials as mount,snapshot_replay as snapshot
from .mount_view_trials import Load,sim,trials

ROOT = Path('artifacts/cl449_async_views')


class Cameras:
    def __init__(self,world,role):
        self.world = world
        self.role = role
        self.tick = 0
        self.left,self.wrist = {},{}
        self.saved = None
        self.hash = sha256()
        self.samples = []

    def capture(self,frames,stream,t):
        im = frames[stream]
        assert im.shape==(480,640,3)
        self.hash.update(im.tobytes())
        self.samples.append((t,stream))
        return vision.sight(im)

    def observe(self,world,history,images,views):
        # At tick k+2 build the packet sent by evaluate at k+3.
        assert world is self.world and self.tick%2==0
        t = self.tick
        images.update(t.to_bytes(4,'little'))
        frames = world.rgb()
        self.left[t] = self.capture(frames,'left',t)
        q = snapshot.drop_bus.pulses.sensor.encoder(np.asarray(world.arena.joints).copy())
        if self.role=='sync':
            ball = self.capture(frames,'wrist',t)
            if ball is not None:
                self.wrist[t] = vision.ray(world._wrist.at(q),ball)
        elif self.saved is not None:
            self.wrist[t-1] = vision.ray(world._wrist.at(.5*(self.q+q)),self.saved)
        self.q = q
        if t<2:
            views.append('pending')
            return None
        k = t-2
        pos,mode = vision.estimate(world._lenses['left'],self.left[k],self.wrist,k,self.role)
        views.append(mode)
        history.append(pos)
        if len(history)<2 or pos is None or history[-2] is None:
            return None
        return np.r_[pos,(pos-history[-2])*30]

    def wrap(self,actor):
        def step(x,q):
            if self.tick%2==1 and self.role not in ('sync','outside'):
                self.saved = self.capture(self.world.rgb(),'wrist',self.tick)
            self.tick += 1
            return actor.step(x,q)
        return step


def run(slot):
    sys.setrecursionlimit(6000)
    start = process_time()
    from scripts.experimental import tt19_so101 as body
    from . import achieved_drop as base
    from . import drop_silhouette,drop_views
    profile = Path(os.environ['WRIST_PROFILE'])
    case = Load('0000',0,32810000)
    twist = (-2.,4.)[slot]
    files = {ROOT/'PROTOCOL.md',Path(__file__),snapshot.ROOT/'table.npz',snapshot.ROOT/'checkpoint.json',
             Path(vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (vision,snapshot,snapshot.drop_bus,vision.fast_white,mount,
                 trials,sim,mount.view,sim.design,body,drop_silhouette,drop_views,base.w.world))
    with ExitStack() as stack:
        with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(twist)):
            a,b,guard = trials.worlds(stack,base,case,profile)
        survey = mount.observe(a,snapshot.restore().arm,case)
        assert 'angle' in survey
        pins = {str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files}
        for role in vision.ROLES:
            cameras = Cameras(a,role)
            players = [snapshot.restore(survey['angle'],slow=True) for _ in range(2)]
            with patch.object(sim,'observe',cameras.observe):
                d = sim.evaluate(a,b,guard,case,cameras.wrap(players[0]),players[1].step,cap=180)
            # Only hash delivered captured images. Discard the old paired frame field.
            del d['pair_sha256']
            d.update(capture_sha256=cameras.hash.hexdigest(),captures=cameras.samples)
            print(slot,role,d['stats']['credited'],d['stats']['ticks'],d['views'].count('both'),flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz',dict(case=asdict(case),record=d,role=role,
                 pins=pins,twist=twist,profile_sha256=base.digest(profile),survey=survey,
                 cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
