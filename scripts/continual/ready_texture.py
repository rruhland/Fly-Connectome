"""CL1620. Static background contrast under full rendered feedback."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import ready_gate_score as grade, desk_cameras as optics
from .ready_gate_play import gate,study,observe_images,packed,analyze,files,ROOT as SOURCE

ROOT = Path('artifacts/cl1620_ready_texture')


def textured(background):
    image = background.copy()
    rng = np.random.default_rng(162000)
    for x,y,r,value in zip(rng.integers(9,415,90),rng.integers(9,263,90),
                           rng.integers(3,9,90),rng.choice((79,108,218,238),90)):
        image[y-r:y+r,x-r:x+r] = value
    return image


def session(g,mode,modules):
    from . import host_delivery as host,renew_motion as base
    records,sessions,receipts,pixels = [],[],[],[]
    with base.condition('cl1420','vision') as run,run.setup(g):
        play = run.play
        offers = list(play.offers(g))
        episode = play.episode
        capture = optics.Stream.image
        def record(stream,stamp,sample):
            if stream.wrist:
                return capture(stream,stamp,sample)
            if not stream.index:
                original = stream.background
                stream.background = textured(original)
                assert not np.array_equal(stream.background,original)
            im = capture(stream,stamp,sample)
            if not stream.index:
                pixels.append([sha256(im.tobytes()).hexdigest(),float(im[:180,:130].std())])
            return im
        @contextmanager
        def tap(*args):
            with episode(*args) as value:
                images = observe_images(play.sim.play.Images,modules,sessions)
                with patch.object(play.sim.play,'Images',images):
                    yield value
        with (patch.object(play,'offers',lambda _: [offers[j] for j in (0,1,8)]),
              patch.object(play,'episode',tap),study.schedule(host,mode,receipts),
              patch.object(optics.Stream,'image',record),
              patch.object(play.sim.play,'save',lambda _,rows:records.extend(rows))):
            play.generate(g)
        archived = play.sim.play.read(study.path(g,mode))
    assert len(records)==len(sessions)==len(archived)==len(pixels)==3
    expected = json.loads((study.ROOT/f'active-{g}.json').read_bytes())['receipts'][mode]
    for previous,current in zip(expected,receipts,strict=True):
        length = min(len(previous),len(current))
        assert previous[:length]==current[:length]
        assert all(latest<=stamp for stamp,_,_,latest in current)
    observations = []
    for a,b,(normal,_),sample in zip(archived,records,sessions,pixels,strict=True):
        assert sample[1]>6.
        assert all(a[k]==b[k] for k in ('offer','seed','level','release_z','angle'))
        row = analyze(b,normal)
        if row['start'] is not None or b['level'] is None:
            grade.check(b,row)
        else:
            # The research motor may withhold a legitimate release.
            assert all(t['issued']==b['prefix']['origin'] and not t['started'] for t in b['trace'])
            row['outcome'] = 'inactive'
        base_start = next((t['i']/30 for t in a['trace'] if t['started']),None)
        row.update(base_start=base_start,by_baseline=row['release'] is not None and
                   (base_start is None or row['release']<=base_start))
        changed = [i for i,(x,y) in enumerate(zip(a['trace'],b['trace'],strict=True))
                   if x['issued']!=y['issued']]
        row.update(changed_writes=changed,pixels=sample,same_contacts=packed(a['contacts'])==packed(b['contacts']))
        observations.append(row)
    return dict(room=g,clock=mode,rows=observations,records=records,receipts=receipts)


def main(g):
    studyfile = SOURCE/'results.json'
    pins = files()
    from . import scene_vertical
    for f in [Path(scene_vertical.__file__),Path(__file__),Path(grade.__file__),ROOT/'PROTOCOL.md',studyfile]:
        pins[str(f.resolve().relative_to(Path.cwd()))] = sha256(f.read_bytes()).hexdigest()
    with gate.pinned() as modules:
        pins.update(modules.pins)
        batches = []
        for clock in ('locked','uniform'):
            sample = session(g,clock,modules)
            batches.append(sample)
            print(g,clock,[(a['outcome'],a['changed_writes'][:2]) for a in sample['rows']],study.cpu(),flush=True)
    with (ROOT/f'room-{g}.json.gz').open('xb') as f:
        f.write(gzip.compress(packed(dict(pins=pins,panels=batches,cpu=study.cpu())),mtime=0))


if __name__=='__main__':
    main(int(sys.argv[1]))
