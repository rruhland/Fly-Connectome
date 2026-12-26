"""CL1190. A single pre-drop camera prompt with simulated operator response."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

from . import grip_pose_play as prior,held_frame
from .grip_pose_play import play,desk

ROOT = Path('artifacts/cl1190_hand_prompt')
ROLES = ('cue','retry','fixed','startup','unassisted')
HEIGHTS = ((331,234,291,323,259,218,316,244,330),(225,325,282,336,242,309,233,327,254),
           (327,277,231,304,337,255,220,317,326),(243,319,331,226,318,263,297,332,241))


def path(g):
    return ROOT/f'part-{g}.json.gz'


def prompt(report):
    return bool({'side_only_missing','top'} & set(report['flags']))


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('measured')
        self.help = role
        if role=='startup':
            self.method = 'startup'


def photos(w,sensor,seed):
    # Earlier independent burst during the stationary hold. Separate jitter,
    # read times and image noise. Clearance always gets new cameras afterwards.
    frames,stamps = [],[]
    def sample(t):
        assert -1.5<=t<-1.0
        return replace(w.sample(t),ball=w.start,fingers=w.start)
    for k in range(2):
        cam = play.sim.play.desk.optics.Stream(w.rig,sensor,bool(k),seed+503000+k)
        rng = np.random.default_rng(seed+504000+k)
        t = -1.416+rng.uniform(0,.016)
        times,pics,slow = [],[],0
        for i in range(10):
            if i:
                delayed = rng.random()<.09 and slow<2
                slow += int(delayed)
                t += .048 if delayed else .032
            if t> -1.017:
                raise ValueError("Preview deadline exceeded")
            frame = cam.image(t,sample)
            cam.index += 1
            pics.append(cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE) if k else frame)
            times.append(float(t))
        frames.append(pics)
        stamps.append(times)
    return dict(report=held_frame.review(*frames),stamps=stamps)


def response(g,j):
    return (.055+np.random.default_rng(1190000+g*9+j).uniform(-.009,.009))


@contextmanager
def setup(g):
    with prior.setup(g):
        original,transfer = play.episode,play.transfer
        scene = play.sim.play.desk
        raw_image = scene.optics.Stream.image
        @contextmanager
        def episode(engine,g,item,last,learner):
            key,_,_,j = item[0]
            learner.wall = 'blue' if g in (1,3) else 'light'
            mode = learner.help
            extra = []
            initial = HEIGHTS[g][j]*.001
            class Drop(scene.World):
                def __init__(self,rig,seed,kind):
                    super().__init__(rig,seed,kind)
                    self.start[2] = initial
                    self.ball[:] = self.start
            def send(header,sample):
                begin = header and not header.get('pause')
                if begin:
                    header = dict(header,preview=mode!='unassisted')
                data = engine(header,sample)
                if begin:
                    extra.extend(data.pop('hold'))
                return data
            with patch.object(scene,'World',Drop),original(send,g,item,last,learner) as out:
                record = out[0]
                assert len(extra)==(0 if mode=='unassisted' else 30)
                record['prefix']['prep'].extend({k:v for k,v in t.items() if k!='steps'} for t in extra)
                def prepare(old,new,at):
                    assert at==old.times[-1]==-.5
                    check = None
                    if extra:
                        old.times = [t-1. for t in old.times]
                        for i,t in enumerate(extra,-45):
                            old.advance(i,t['steps'])
                        _,sensor = play.sim.motor.prior.rig_for(key['mode'],key['flex'])
                        # Do not let this burst initialize the player's blade rotation.
                        with patch.object(scene.optics.Stream,"image",raw_image):
                            check = photos(old,sensor,key["seed"])
                    change = mode=='fixed' or (mode in ('cue','startup') and prompt(check['report']))
                    if change:
                        new.start[2] -= response(g,j)
                        new.ball[:] = new.start
                    record.update(preview=check,changed=change,release_z=float(new.start[2]))
                    transfer(old,new,at)
                with patch.object(play,'transfer',prepare):
                    yield out
                w, = out[2]
                assert w.start[2]==record['release_z']
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode,SCRIPT='hand_prompt'):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
