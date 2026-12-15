"""CL180. Reference extended camera with its geometry visible."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

from . import event_transfer_score as score
from .event_transfer_score import pairs, TRAIN, TEST, proxy, digest, _read, _write

ROOT = Path('artifacts/cl180_visible_events')
BASE = proxy.ROOT/'results.json'


def capture(mj, views, correction):
    a = views.arena
    a._color_roles()
    mj.mj_kinematics(a.model,a.data)
    mj.mj_camlight(a.model,a.data)
    cam = a.data.camera(views.camera.id)
    position, axes = cam.xpos.copy(), cam.xmat.reshape(3,3).copy()
    flip = pairs.view.RAYS
    try:
        # The CL179 exposure helper stores the displacement along its compact +z axis.
        off = (views.aperture - views.nominal) @ views.axes[:,2]
        cam.xpos[:] = position+axes[:,2]*off
        cam.xmat[:] = (axes@flip@correction@flip).ravel()
        renderer = views.renderer
        renderer.update_scene(a.data,camera=views.camera.id,scene_option=views.options['extended'])
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        return renderer.render().copy()
    finally:
        cam.xpos[:] = position
        cam.xmat[:] = axes.ravel()


class Extended(pairs.view.c.WristViews):
    def __init__(self,*args):
        super().__init__(*args)
        self.nominal = np.array(self.aperture)
        assert self.camera.fovy[0] == 134.


def render(game):
    with patch.object(pairs,'ROOT',ROOT), patch.object(pairs.view,'capture',capture), \
            patch.object(pairs.view.c,'WristViews',Extended):
        pairs.run(game,1)
    path = ROOT/f'pairs-{game}.json'
    log = _read(path)
    log['pins'][str(Path(__file__).relative_to(Path.cwd()))] = digest(__file__)
    _write(path,log)


def report():
    old = _read(BASE)['replays']
    for g,src in zip(TRAIN,old,strict=True):
        with np.load(ROOT/f'pairs-{g}.npz') as data:
            for i,row in enumerate(src['frames']):
                assert data['tick'][i]==row['tick']
                assert data['mask'][i,0].sum()==row['visible_ball_pixels']
                assert proxy.polarity_proposal(data['events'][i,0],11)==row['event']['native']['proposal']
                pos = data['xy'][i,0]
                assert (pos.tolist() if np.isfinite(pos).all() else None)==row['rgb']['native']['proposal']
    with patch.object(score,'ROOT',ROOT):
        result = score.report()
    result['pins'][str(BASE)] = digest(BASE)
    return result


if __name__=='__main__':
    if 'render' in sys.argv:
        for g in TRAIN+TEST:
            render(g)
    r = report()
    _write(ROOT/'results.json',r)
    print(r['updates'],r['commands'],r['render_cpu'],r['score_cpu'],r['overlap'])
    for p in r['panels']:
        print(p['passed'],p['overall'],p['high'])
        print([[g['n'],g['visible'],g['support'],*[v['hits'] for v in g['methods'].values()]] for g in p['games']])
