"""CL1626. Two observation-only comparators using the same public pixels."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import pause_match as observer, release_window as timing, release_identity_images as offsets
from . import swept_support_images as panel
from .swept_support_images import optics,scene,ready_gate

ROOT = Path('artifacts/cl1626_pause_match')
KINDS = (*panel.KINDS,'nudge','swap30')
ORIGINAL = panel.Situation


def motion_case(_seed,kind):
    g = _seed-162400
    seed = 162600+g
    if kind in ('swap30','nudge'):
        offer = offsets.Offer(seed,kind)
        if kind=='nudge':
            offer.arrival = offer.deadline(kind)
    else:
        offer = ORIGINAL(seed,kind)
    base_overlay = offer.overlay
    def overlay(k,t,image):
        import cv2
        base_overlay(k,t,image)
        if not k and g>=4 and t>0:
            shift = np.array([[1.,0.,3.*np.sin(25*t)],[0.,1.,1.5*np.sin(19*t)]])
            image[:] = cv2.warpAffine(image,shift,(image.shape[1],image.shape[0]),
                                      borderMode=cv2.BORDER_REPLICATE)
    offer.overlay = overlay
    return offer


def trial(g,kind,model,modules):
    import cv2
    from contextlib import contextmanager
    from dataclasses import replace
    original_colors = ((184,157,118),(99,109,120),(193,185,182),(84,107,165))
    default,wall,make = scene.view,scene.wall,scene.sim.motor.prior.rig_for
    raw = panel.separation.Images
    def room(lens,i):
        return cv2.merge([wall(lens,162600+3*g+j)[:,:,j] for j in range(3)])
    @contextmanager
    def setup(_index,i,_roll):
        with default((g+1)%4,i,(9.,-13.,4.,-7.)):
            yield
    def optics_for(mode,flex):
        rig,sensor = make(mode,flex)
        return rig,replace(sensor,gain=sensor.gain*(.96 if g%3 else 1.06))
    def stream(rig,sensor,seed,fit):
        return raw(rig,sensor,seed+200,fit)
    with (patch.object(panel,'Situation',motion_case),patch.object(panel,'COLORS',original_colors),
          patch.object(scene,'view',setup),patch.object(scene,'wall',room),
          patch.object(scene.sim.motor.prior,'rig_for',optics_for),
          patch.object(panel.separation,'Images',stream)):
        r = panel.render(g,kind,model,modules)
    r['seed'] += 200
    if kind=='swap30':
        r.update(deadline=None,release=None)
    return r


def run(g):
    import cv2
    from . import desk_marks
    cv2.setNumThreads(1)
    paths = [ROOT/'PROTOCOL.md',Path(__file__),*(Path(m.__file__) for m in
                  (observer,observer.core,panel,offsets,timing,timing.envelope,desk_marks,scene,scene.study,
                   scene.sim.motor.prior,ready_gate,panel.ready_texture,panel.support_relock,panel.identity_gap,
                   panel.panel,panel.separation,panel.panel.residual,optics))]
    files = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    model = panel.panel.residual.fit(panel.panel.residual.pairs()[:4],False)
    rows = []
    with ready_gate.pinned() as modules,patch.object(panel.sense,'Support',observer.Bilateral):
        files.update(modules.pins)
        if g==0:
            old = panel.ROOT/'room-7.json.gz'
            files[str(old)] = sha256(old.read_bytes()).hexdigest()
            known = json.loads(gzip.decompress(old.read_bytes()))['rows']
            previous, = [a for a in known if a['kind']=='hidden']
            check = panel.render(7,'hidden',model,modules)
            assert check['prefix']==previous['prefix']
            assert timing.trial(check)==timing.trial(previous)
            rows.append(check)
        for k in KINDS:
            item = trial(g,k,model,modules)
            rows.append(item)
            print(g,k,item['ready'],item['research'],process_time(),flush=True)
    assert len({r['prefix'] for r in rows[-len(KINDS):]})==1
    with (ROOT/f'room-{g}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(pins=files,rows=rows,cpu=process_time()),
                   allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    run(int(sys.argv[1]))
