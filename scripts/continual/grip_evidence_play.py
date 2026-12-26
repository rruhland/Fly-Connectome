"""CL1621. Rerender CL1620, isolate optical causes at the original cue only."""
from base64 import b64encode,b64decode
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

from . import ready_texture as base, grip_evidence as test
from .ready_texture import gate,optics,packed,study

ROOT = Path('artifacts/cl1621_grip_evidence')
VARIANTS = ('raw','no_hand','no_ball','spotted')


def encoded(pair):
    image,top = pair
    assert image.dtype==np.uint8 and image.shape==(89,73)
    return [b64encode(image.tobytes()).decode('ascii'),top]


def decoded(pair):
    data,top = pair
    return np.frombuffer(b64decode(data,validate=True),np.uint8).reshape(89,73),top


@contextmanager
def alter(kind):
    """Evaluator-only. Keep camera, exposure, motion and compression the same."""
    original = optics.paint
    def paint(image,camera,rig,frame):
        if kind=='raw':
            return original(image,camera,rig,frame)
        if kind=='no_hand':
            return original(image,camera,rig,replace(frame,fingers=None))
        original(image,camera,rig,replace(frame,ball=None))
        if kind=='no_ball':
            return
        assert kind=='spotted'
        if frame.fingers is not None:
            for sign in (-1.,1.):
                p = frame.fingers+np.array([.001,sign*.024,.006])
                for z in (.018,.043,.068):
                    optics.polygon(image,camera.sphere(p+optics.UP*z,.0045),(32,32,32))
        if frame.ball is not None:
            optics.polygon(image,camera.sphere(frame.ball),(15,126,248))
    with patch.object(optics,'paint',paint):
        yield


def evidence(before,after,down):
    grip = sys.modules['scripts.continual.bounce_grip']
    a = test.scores(before,after,down,test.ORIGINAL)
    b = test.scores(before,after,down,test.LOWER)
    assert test.vote(a)==grip.fingers(before,after,down)
    fields = grip.evidence(before,after,down,1.75)
    return dict(original=a,lower=b,original_vote=test.vote(a),lower_vote=test.vote(b),
                **fields,reason=grip.motion(dict(down=down,**fields)),
                veto=test.veto(before,after,down))


def inspect(frames,cache,render):
    smear = sys.modules['scripts.continual.bounce_smear']
    track = frames.track
    row, = track.observations
    source,now,down = row['source'],row['stamp'],row['down']
    assert track.released and track.rest[0]==source and track.contrast==1.75
    transform = {t:np.asarray(mat) for t,mat in frames.transforms if mat is not None}
    def image(t,kind):
        stream,stamp,sample,digest = cache[t]
        pixels = render(stream,stamp,sample)
        if kind=='raw':
            assert sha256(pixels.tobytes()).hexdigest()==digest
        gray = cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY)
        return smear.patch((t,gray,transform[t]),*track.rest[1:4])
    probes = {}
    for kind in VARIANTS:
        with alter(kind):
            before,after = image(source,kind),image(now,kind)
        vote = evidence(before,after,down)
        if kind=='raw':
            assert encoded(before)==encoded(track.grip)
            assert all(row[k]==vote[k] for k in ('attached','texture','outline'))
            assert vote['reason'] is None
        probes[kind] = dict(before=encoded(before),after=encoded(after),**vote)
    return dict(observation=row,cue=track.cue,context=track.events,probes=probes)


@contextmanager
def instrument(reports):
    # Only the observer sees delivered pixels. The grader saves the renderer
    # at each exposure so alternatives can be evaluated after the decision.
    original = optics.Stream.image
    pending = []
    grading = False
    def render(stream,stamp,sample):
        # Repeat the installed rotation using the already inferred first-frame
        # angle. The host exposure offset was applied before this layer.
        nonlocal grading
        assert stream.index>0
        grading = True
        try:
            return type(stream).image(stream,stamp,sample)
        finally:
            grading = False
    def capture(stream,stamp,sample):
        pixels = original(stream,stamp,sample)
        if not stream.wrist and not grading:
            pending.append((copy(stream),stamp,sample))
        return pixels

    class Observed(gate.Shadow):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.primary = not kwargs.get('fixed')
            self.cache = {}
            if self.primary:
                pending.clear()

        def observe(self,now,table,arm):
            if self.primary:
                for (t,pixels), exposure in zip(table,pending,strict=True):
                    self.cache[t] = (*exposure,sha256(pixels.tobytes()).hexdigest())
                pending.clear()
            done = self.done
            super().observe(now,table,arm)
            if self.primary and not done and self.done:
                assert 'release' in self.timeline[-1]
                reports.append(inspect(self.frames,self.cache,render))
                self.cache.clear()
    with patch.object(optics.Stream,'image',capture),patch.object(gate,'Shadow',Observed):
        yield


def source(g):
    return base.ROOT/f'room-{g}.json.gz'


def generate(g,modules):
    prior = json.loads(gzip.decompress(source(g).read_bytes()))
    assert all(prior['pins'][k]==v for k,v in modules.pins.items())
    panels = []
    for panel in prior['panels']:
        start = study.cpu()
        reports = []
        with instrument(reports):
            current = base.session(g,panel['clock'],modules)
        assert packed(current)==packed(panel) and len(reports)==3
        for a,r in zip(panel['rows'],reports,strict=True):
            assert a['history'][-1]['release']==r['observation']['stamp']
            r.update(seed=a['seed'],offer=a['offer'],release=a['release'],start=a['start'],
                     powered=a['powered'],commands=a['commands'])
        panels.append(dict(room=g,clock=panel['clock'],rows=reports,
                           panel_hash=sha256(packed(current)).hexdigest()))
        print(g,panel['clock'],study.cpu()-start,
              [[r['probes'][k]['veto'] for k in VARIANTS] for r in reports],flush=True)
    return panels


def main():
    costs,panels = [],[]
    files = [Path(__file__),Path(base.__file__),Path(test.__file__),Path(gate.__file__),
             Path(optics.__file__),ROOT/'PROTOCOL.md',*(source(g) for g in range(4))]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}
    with gate.pinned() as modules:
        for g in range(4):
            if costs and study.cpu()+max(costs)*1.15>235:
                break
            start = study.cpu()
            panels.extend(generate(g,modules))
            costs.append(study.cpu()-start)
    results = dict(pins=pins,git=modules.pins,panels=panels)
    output = ROOT/'results.json.gz'
    if output.exists():
        previous = json.loads(gzip.decompress(output.read_bytes()))
        previous.pop('cpu')
        assert previous==results
    else:
        results['cpu'] = costs
        with output.open('xb') as stream:
            stream.write(gzip.compress(packed(results),mtime=0))
    print('Total CPU',study.cpu(),flush=True)


if __name__=='__main__':
    main()
