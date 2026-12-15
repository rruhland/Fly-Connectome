"""CL181. Camera pose substitutions on previously verified table starts."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import camera_recall as render, camera_games_score as archive
from .camera_recall import _read, _write, digest

ROOT = Path('artifacts/cl181_jaw_transfer')


def roster(seed):
    return np.random.default_rng(seed).uniform(-1,1,size=(2,16,4))*[5,5,10,.006]


def schedule():
    return [key for key,_ in archive.schedule(range(4))]


def capture(slot):
    # camera_recall renders the same pose list on each of four starts.
    # Keep the two selected images per start after checking every nominal image.
    shots = [schedule().index((slot,i)) for i in range(4)]
    poses = [(0,0,0,0),*roster(18100)[:,shots].reshape(-1,4)]
    with patch.multiple(render,ROOT=ROOT,POSES=poses):
        render.render(slot)
    dest = ROOT/f'views-{slot}.npz'
    with np.load(dest) as f:
        frames = np.stack([v[[0,1+i,5+i]] for i,v in enumerate(f['rgb'])])
    np.savez_compressed(dest,rgb=frames)
    meta = dest.with_suffix('.json')
    m = _read(meta)
    for f in (dest,Path(__file__),Path(archive.__file__)):
        m['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    m['indices'] = shots
    _write(meta,m)


if __name__=='__main__':
    capture(int(sys.argv[1]))
