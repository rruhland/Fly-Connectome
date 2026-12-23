"""CL721. Maintain object identity across the departure from a steady pose."""
from dataclasses import replace
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import separation_panel as panel
from . import separation as gate
from . import exposure_play as play

ROOT = Path('artifacts/cl721_identity_gap')
NEGATIVE = ('vanish','cover','near','carry','hidden')
KNOWN = ('vanish','cover')


class Departure:
    """Each view uses its own mark times and locally measured scale."""
    def __init__(self, stamp, ball):
        self.last = self.rest = stamp
        self.origin = ball
        self.began = None
        self.broken = False

    def update(self, stamp, ball):
        if stamp < self.last:
            raise ValueError('Images out of order')
        if not ball or stamp==self.last or self.broken:
            return
        x,y,r = self.origin
        u,v,_ = ball
        dy = (v-y)/r
        dt = stamp-self.last
        self.last = stamp
        if dt>.085 or abs(u-x)>1.25*r:
            self.broken = True
        elif self.began is None:
            if dy<.14:
                self.rest = stamp
                return
            # A gravity-scale departure from rest allows 20 ms of unknown
            # onset within the last apparent pause, and 3 mm localization error.
            if .020*dy > .003 + .5*14*(stamp-self.rest+.020)**2 or dy>2.8:
                self.broken = True
            else:
                self.began = stamp
        elif dy<.08:
            self.broken = True


class Identity:
    def __init__(self):
        self.gap = gate.Clearance()
        self.side = self.wrist = None
        self.allowed = False

    def observe(self, row, wrist, now):
        prior = self.gap.lock
        evidence = self.gap.observe(row,wrist,now)
        if self.gap.lock is not prior:
            self.side = Departure(row['stamp'],self.gap.lock[:3])
            self.wrist = Departure(wrist['stamp'],wrist['ball'])
        if self.side and not self.allowed:
            self.side.update(row['stamp'],row['ball'])
            if wrist:
                self.wrist.update(wrist['stamp'],wrist['ball'])
            # A veto at the first apparent separation is final for this pause.
            if evidence['allowed'] and evidence['evidence']:
                a,b = self.side,self.wrist
                self.allowed = bool(not a.broken and not b.broken and a.began is not None
                                    and b.began is not None and abs(a.began-b.began)<=.060)
        evidence['verified'] = self.allowed
        evidence['continuity'] = ([dict(began=d.began,broken=d.broken) for d in (self.side,self.wrist)]
                                  if self.side else None)
        return evidence


class Combined(panel.Offer):
    def __init__(self,seed,kind):
        self.challenge = kind
        super().__init__(seed,'second' if kind in ('vanish','cover','near') else kind)

    def sample(self,t):
        f = super().sample(t)
        if self.kind=='second' and t>0:
            return replace(f,ball=None)
        return f

    def overlay(self,k,t,image):
        if self.challenge!='near':
            return super().overlay(k,t,image)
        if t>.040:
            import cv2
            point = self.start-panel.optics.UP*(.027+min(.088,.75*(t-.040)))
            point[1] += .008
            lens = self.rig.wrist(self.sample(t)) if k else self.rig.table()
            poly = lens.sphere(point,.024)
            if poly is not None:
                cv2.fillConvexPoly(image,np.rint(poly).astype(np.int32),(14,116,227),cv2.LINE_AA)

    def paint(self,original):
        def draw(image,lens,rig,frame):
            original(image,lens,rig,frame)
            if self.challenge=='cover' and frame.ball is None:
                panel.optics.polygon(image,lens.sphere(frame.fingers,.021),(108,126,154))
        return draw


def run(seed, mode, kind, model):
    rig,sensor = panel.camera.fixture(mode)
    scene = Combined(seed,kind)
    scene.rig = rig
    images = gate.Images(rig,sensor,seed,model)
    actor = Identity()
    trace = []
    # Local to one offline renderer process. No change to the detector.
    with patch.object(panel.optics,'paint',scene.paint(panel.optics.paint)):
        for i in range(-15,28 if kind=='abort' else 15):
            now = i/30.
            for row,wrist in images.read(now,scene.sample,scene.overlay):
                note = actor.observe(row,wrist,now)
                trace.append(dict(**note,ball=row['ball'],wrist=wrist))
    ts = {k:next((r['read'] for r in trace if r[k]),None) for k in ('allowed','verified')}
    return dict(kind=kind,mode=mode,seed=seed,release=scene.release,
                contact=None if scene.release is None else scene.release+scene.arrival,
                times=ts,trace=trace)


def main(index):
    import cv2
    cv2.setNumThreads(1)
    model = panel.residual.fit(panel.residual.pairs()[:4], False)
    start = process_time()
    seed = 71815-index if index<0 else 72101+index
    cases = KNOWN if index<0 else NEGATIVE+panel.FREE
    records = [run(seed,mode,k,model) for mode in ('fast','moved') for k in cases]
    play.save(ROOT/f'case-{seed}.json.gz',records)
    print(seed,'CPU',process_time()-start)


if __name__ == '__main__':
    main(int(sys.argv[1]))
