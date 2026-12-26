"""CL1624. Paired rendered drops and held descents, no arm activation."""
from dataclasses import replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time,perf_counter
from unittest.mock import patch

import numpy as np

from . import ready_gate, ready_texture, swept_support as sense, support_relock, scene_vertical as scene
from .support_relock import panel,separation,identity_gap
from .separation_panel import optics

ROOT = Path('artifacts/cl1624_swept_support')
FREE = ('drop','retreat','abort')
HELD = ('carry','gravity','hidden','slip','pickup','near')
KINDS = FREE+HELD
COLORS = ((108,126,154),(129,129,129),(202,202,202),(160,123,91))


class Situation(identity_gap.Combined):
    def __init__(self,seed,kind):
        super().__init__(seed,'carry' if kind=='pickup' else kind)
        self.pickup = kind=='pickup'

    def sample(self,t):
        f = super().sample(t)
        if self.pickup:
            # A grasped ball descends 33 mm, then moves upward in the same grip.
            offset = min(.033,max(0.,min(.5*t,.35*(.16-t))))
            pos = self.start-panel.optics.UP*offset
            return replace(f,ball=pos,fingers=pos)
        return f


def render(g,kind,model,modules):
    from . import desk_marks
    seed = 162400+g
    offer = Situation(seed,kind)
    color = COLORS[(g%4+g//4)%4]
    sensor = ('roll','slow')[(g+g//4)%2]
    paint = optics.polygon
    def tint(im,pts,rgb):
        paint(im,pts,color if rgb==(108,126,154) else rgb)
    observer = ready_gate.Shadow(modules)
    actor = identity_gap.Identity()
    tracker = desk_marks.PersistentStreak()
    memory = sense.Support()
    history,features = [],[]
    prefix = sha256()
    with scene.view(g%4,seed,(-10.,7.,12.,-5.)),patch.object(optics,'polygon',tint):
        rig,exposure = scene.sim.motor.prior.rig_for(sensor,True)
        offer.rig = rig
        images = separation.Images(rig,exposure,seed,model)
        side = images.streams[0]
        side.background = ready_texture.textured(side.background)
        for i in range(-15,28 if kind=='abort' else 13):
            now = i/30
            batch = [[],[]]
            def record(k,t,image):
                offer.overlay(k,t,image)
                batch[k].append((t,image))
                if now<=0:
                    prefix.update(image.tobytes())
            for row,wrist in images.read(now,offer.sample,record):
                t,im = row['stamp'],row['image']
                prior = actor.gap.lock
                note = actor.observe(row,wrist,now)
                history.append(dict(gate=note,stamp=t,lock=prior is not actor.gap.lock))
                mark = tracker.locate(t,im)
                if mark is None:
                    mark = desk_marks.small_recovery(tracker,t,im)
                start = perf_counter()
                value = memory.observe(t,im,mark,now)
                features.append(dict(stamp=t,read=now,mark=mark,support=value,
                                     elapsed_ms=1000*(perf_counter()-start)))
            observer.observe(now,*batch)
    permission = support_relock.decisions(history)
    research = next((a['stamp'] for a in history if a['gate']['verified']),None)
    cue = next((a['release'] for a in observer.timeline if 'release' in a),None)
    ready = next((a['read'] for a in observer.timeline if 'release' in a),None)
    assert all(t is None or any(z['stamp']==t for z in features) for t in (research,cue))
    return dict(seed=seed,kind=kind,sensor=sensor,color=color,prefix=prefix.hexdigest(),
                release=offer.release,deadline=None if offer.release is None else offer.release+offer.arrival,
                research_stamp=research,research=permission['relock'],original=permission['original'],
                ready=ready,ready_stamp=cue,history=history,timeline=observer.timeline,features=features)


def run(g):
    import cv2
    from . import desk_marks
    cv2.setNumThreads(1)
    model = panel.residual.fit(panel.residual.pairs()[:4],False)
    paths = [ROOT/'PROTOCOL.md',Path(__file__),*(Path(m.__file__) for m in
             (ready_gate,ready_texture,desk_marks,sense,support_relock,support_relock.prior,
              scene,scene.study,scene.sim.motor.prior,panel,panel.residual,optics,separation,identity_gap))]
    files = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    rows = []
    with ready_gate.pinned() as modules:
        files.update(modules.pins)
        for k in KINDS:
            r = render(g,k,model,modules)
            rows.append(r)
            print(g,k,r['ready'],r['research'],process_time(),flush=True)
    assert len({r['prefix'] for r in rows})==1
    with (ROOT/f'room-{g}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(pins=files,rows=rows,cpu=process_time()),
                 allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    run(int(sys.argv[1]))
