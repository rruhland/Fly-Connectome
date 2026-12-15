"""CL266. Replay the same recorded actions, changing only the RGB palette."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import mapping_drop as job,ball_color as detector
from .mapping_drop import _write,_read,digest
from scripts.experimental import tt1061_wrist_bounce as world,tt20_fixture as venue

ROOT = Path('artifacts/cl266_ball_color')
IDS = (1,2,5,6,8,11,12,15)
WHITE = (.95,)*3


def vector(s):
    return None if s is None else [*s.center,s.radius]


def replay(idx,role,files):
    slot,p = job.KEYS[idx%8]
    path = job.ROOT/f'{idx}-{role}.json.gz'
    files.add(path)
    data = _read(path)
    assert data['trial']['seed']==job.SEED+idx
    with patch.object(job.old,'ANGLES',job.CATALOGS[idx//8].TOOLS),job.old.scene(slot):
        w = world.WristWorld(view='wrist',physics=job.PROFILES[p])
    ordinary,pale = sha256(),sha256()
    frames = []
    seconds = [0.,0.,0.]
    with closing(w):
        w.reset(job.SEED+idx)
        for hist,u in zip(data['history'],data['trial']['actions'],strict=True):
            a = w.rgb()['wrist'].copy()
            ordinary.update(a.tobytes())
            with patch.object(venue,'BALL_ORANGE',WHITE):
                b = w.rgb()['wrist']
            np.testing.assert_array_equal(w.arena.model.geom('ball').rgba[:3],np.array(WHITE,np.float32))
            pale.update(b.tobytes())
            ref = vector(detector.orange(a))
            assert ref==hist[2]
            row = [ref]
            for j,(fn,im) in enumerate(((detector.orange,b),(detector.automatic,b),(detector.automatic,a))):
                start = process_time()
                sight = fn(im)
                seconds[j] += process_time()-start
                row.append(vector(sight))
            frames.append(row)
            w.step(np.array(u))
        assert w.record()==data['trial']
    assert ordinary.hexdigest()==data['rgb'] and ordinary.digest()!=pale.digest()
    return dict(index=idx,role=role,frames=frames,rgb=ordinary.hexdigest(),white=pale.hexdigest(),seconds=seconds)


def run(idx):
    sys.setrecursionlimit(5000)
    start = process_time()
    files = {Path(m.__file__) for m in (detector,world,venue,job,job.old)}
    files.update((ROOT/'PROTOCOL.md',ROOT/'VISIBILITY.md',Path(__file__),
                  Path('scripts/experimental/tt29_fast_camera.cpp'),Path('scripts/experimental/tt29_fast_camera.py')))
    assert idx in (*IDS,0)
    rows = [replay(idx,k,files) for k in (('six','zero') if idx else ('six',))]
    result = dict(rows=rows,cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    _write(ROOT/f'path-{idx}.json' if idx else Path('/tmp/cl266-dev.json'),result)
    print(idx,result['cpu'],flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
