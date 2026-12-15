"""CL250. Matched camera poses with both gripper and racket visible."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import context_views as render, jaw_transfer as jaw
from .context_views import base,camera,job,digest,_read,_write

ROOT = Path('artifacts/cl250_jaw_context')


def schedule(launch):
    ids = list(dict.fromkeys(launch))
    angles = np.random.default_rng(250).uniform(-1,1,(len(ids),4))*[5,5,10,.006]
    return angles[[ids.index(v) for v in launch]]


def run(slot):
    masks = []
    original = camera.v.capture
    def capture(mj,views,rotation):
        rgb = original(mj,views,rotation)
        masks.append(np.packbits(jaw.previous.mask(rgb),axis=-1))
        return rgb
    with patch.multiple(render,ROOT=ROOT,schedule=schedule),patch.object(camera.v,'capture',capture):
        render.run(slot)
    dest = ROOT/f'views-{slot}.npz'
    meta = dest.with_suffix('.json')
    info = _read(meta)
    with np.load(dest) as f:
        data = dict(f)
    assert len(masks)==3*len(data['mask'])
    np.savez_compressed(dest,**data,jaws=np.stack(masks)[2::3])
    for f in (dest,Path(__file__),Path(jaw.previous.__file__)):
        info['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    _write(meta,info)


if __name__=='__main__':
    run(int(sys.argv[1]))
