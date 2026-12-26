"""CL1616. Image-only shadow of the public Ready lock and release checks."""
from collections import deque
from contextlib import contextmanager
from hashlib import sha256
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

PIN = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91'
# Pure dependencies in import order. No camera, arm, launcher or transport imports.
NAMES = ('scene perspective desk onset carry detach edge smear cadence coupling grip '
         'pitch leverage time exposure relay measured grip7').split()


@contextmanager
def pinned():
    """Load only the named observation modules from the fixed public Git tree."""
    pins, loaded = {}, {}
    try:
        names = ['scripts.continual.bounce_'+x for x in NAMES] + ['scripts.bouncing.desk']
        for name in names:
            if name in sys.modules:
                raise RuntimeError('Unexpected module already loaded: '+name)
            path = PIN+':'+name.replace('.', '/')+'.py'
            src = subprocess.check_output(['git', 'show', path])
            pins[path] = sha256(src).hexdigest()
            module = ModuleType(name)
            module.__package__ = name.rpartition('.')[0]
            loaded[name] = sys.modules[name] = module
            exec(compile(src, path, 'exec'), vars(module))
        yield SimpleNamespace(desk=loaded[names[-1]], pins=pins,
                              scene=loaded['scripts.continual.bounce_perspective'].Relight)
    finally:
        for name in loaded:
            del sys.modules[name]


class Fixed:
    """Diagnostic only. The external camera is assumed fixed and known stable."""
    def observe(self, image, ball, face, shape):
        return dict(scene=0, transform=np.eye(2,3), texture=True,
                    ball=ball, blade=face, shape=shape)


class Shadow:
    """No simulator, motor, release time, or baseline activation input."""
    def __init__(self, modules, *, fixed=False):
        from . import desk_marks
        self.desk = modules.desk
        self.scene = Fixed() if fixed else modules.scene()
        self.side = desk_marks.PersistentStreak()
        self.wrist = desk_marks.LightTrack()
        self.arms = deque(maxlen=12)
        self.recent = deque(maxlen=4)
        self.frames = self.rig = self.last = None
        self.reads = 0
        self.timeline = []
        self.done = False

    def observe(self, now, table, arm):
        """Each list contains newly delivered (stamp, BGR image) pairs."""
        import cv2
        from . import desk_marks
        if self.last is not None and now <= self.last:
            raise ValueError('Non-increasing exchange')
        for batch in table, arm:
            if any(t > now for t, _ in batch):
                raise ValueError('Unavailable image')
            if any(a[0] >= b[0] for a,b in zip(batch,batch[1:])):
                raise ValueError('Unordered image batch')
        self.last = now
        if self.done:
            return
        # The simulation gives delivery on a read, not measured detector CPU time.
        for t, image in arm:
            self.arms.append(dict(stamp=t, processed=now, mode='auto', fast=True,
                                  ball=self.wrist.locate(t,image)))
        rows, marks = [], []
        for t, image in table:
            ball = self.side.locate(t,image)
            if ball is None:
                ball = desk_marks.small_recovery(self.side,t,image)
            face, shape = desk_marks.black_face(image)
            registered = self.scene.observe(image,ball,face,shape)
            marks.append(dict(stamp=t, scene=registered['scene'], texture=registered['texture'],
                              registered=registered['transform'] is not None,
                              face=face is not None, ball=ball is not None))
            self.recent.append(registered)
            rows.append(dict(stamp=t, processed=now, mode='auto', fast=True, native=True,
                             registered=registered, edge_color=image,
                             gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)))
        line = dict(read=now, side=len(table), wrist=len(arm), marks=marks)
        self.timeline.append(line)
        if self.frames is None:
            if not rows:
                return
            current = self.recent[-1]['scene']
            try:
                blade = self.desk.blade_reference([r for r in self.recent if r['scene']==current])
            except ValueError:
                return
            self.rig = self.desk.Desk(None,0.,blade,True,scene=current)
            self.frames = self.desk.DeskFrames(blade,now)
            self.frames.use_pause()
            self.frames.use_edge(enabled=True,grip=True,reactive=True,grip7=True)
            line['blade'] = blade.tolist()
            return
        data = dict(table=rows, arm=list(self.arms))
        if self.rig.changed(data,waiting=True):
            line['reason'] = ('scene' if rows[-1]['registered']['scene']!=self.rig.scene
                              else 'blade')
            line['changed'] = self.done = True
            return
        f = self.frames
        for stamp, _, blade, _, pair in f.take(data,now):
            f.point(stamp,blade,pair,np.zeros(3))
            if self.reads >= 2 and f.track.released:
                line.update(release=stamp, cue=f.track.cue)
                self.done = True
                break
        line.update(locked=bool(f.locked(now)), checks=len(f.track.observations),
                    vetoes=[row[1] for row in f.track.vetoes])
        self.reads += 1
