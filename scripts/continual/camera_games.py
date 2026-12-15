"""CL174. Native action catalog and corresponding launch-only camera views."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from . import camera_recall as prior
from .single_table import live,deck,digest,_read

ROOT = Path('artifacts/cl174_camera_games')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2416_cl174_roster'
TOOLS = (.065,-.065,.175,-.175)
POSES = [(0,0,0,0),(4,-2,9,.005),(-4,2,-9,-.005)]
OFFSETS = dict(zero=0.,left=-.06,right=.06,far_left=-.18,far_right=.18)


def context():
    return patch.multiple(deck,ROOT=ROOT,PLAN=PLAN,RESERVE=RESERVE,DECK=RESERVE/'allocation.json',
                          SOURCE=ROOT/'sources.json.gz',SEED=31674000)


def setup():
    return patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck,ANGLES=TOOLS,ROLES=tuple(OFFSETS))


def protocol(i,name):
    p = live.protocol(i,name)
    for f in (Path(__file__),prior.ROOT/'results.json'):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    p['gate'] = 'CL174 optical calibration catalog only.'
    return p


def run(slot,role):
    assert _read(prior.ROOT/'results.json')['advance']
    original = live.protocol
    capture = live.self_view.capture
    index = iter(range(4))
    def take(mj,views,default):
        opening = next(index)
        images = []
        base = np.array(views.aperture)
        try:
            for x,y,z,off in POSES:
                views.aperture = base-off*views.axes[:,2]
                images.append(capture(mj,views,Rotation.from_rotvec(np.deg2rad([x,y,z])).as_matrix()))
        finally:
            views.aperture = base
        np.savez_compressed(live.folder(slot,role)/f'views-{opening:02}.npz',rgb=np.stack(images))
        return images[0]
    class Constant(live.Calibration):
        def __init__(self,arm,shift,name):
            super().__init__(arm,shift,'zero')
            self.amount = OFFSETS[name]
    def build(i,name):
        with patch.object(live,'protocol',original):
            return protocol(i,name)
    with (context(),setup(),patch.object(live.self_view,'capture',take),
          patch.multiple(live,protocol=build,Calibration=Constant)):
        live.run(slot,role)
    assert next(index,None) is None


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    if len(sys.argv)==1:
        with context():
            deck.design()
    else:
        run(int(sys.argv[1]),sys.argv[2])
