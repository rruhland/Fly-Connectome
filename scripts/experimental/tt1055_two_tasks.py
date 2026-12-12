"""Try one physical camera attachment and lens on both native skills."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1052_wrist_live as table, tt1070_wrist_switch as bounce
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_so101 import WRIST_CAMERA, BLADE, GRIP_BODY
from .tt19_view_trial import CAMERAS
from .tt29_fast_camera import StereoRenderer
from .tt29_vision import Rig
from . import tt93_open_wrist_fixture as board

ROOT = Path('artifacts/tt1055_two_tasks')
PLAN = ROOT/'protocol.json'
FOV = 134.
# Mechanical design from development trajectories only, in the gripper frame.
SPEC = dict(aperture=[.09,.138,.065],axes=[
    [-.8204993978362018,.31178616582463237,.47913476700277613],
    [.08901110080686112,-.7582592973651774,.6458481724774158],
    [.5646749171723324,.5725663496570873,.5943988670554287]])
C = table.course


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), C.PLAN, table.PLAN, bounce.PLAN, Path(bounce.V.__file__),
             Path(bounce.M.__file__), Path(bounce.B.__file__), Path(bounce.W.__file__)]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        spec=SPEC, fovy=FOV, test=[10,11], bounce_seed=_read(bounce.PLAN)['seeds'][0],
        method='Mechanical feasibility only. Select one longer opaque TT93-style '
        'support based on projecting TT1051 first two calibration swings and '
        'TT1068 earlier carry trajectories in the local gripper frame. Use the '
        'same 134 degree 384x288 moving camera, unmodified TT905 left lens, and '
        'known surveyed extrinsics on both tasks. Compare hybrid to wrist only '
        'on two TT1052 starts capped at two arm returns and one TT1070 native '
        'drop capped at 150 controls. Separate motor instances. Historical '
        'examples, no mount learning, no cross-task policy claim.'))


def hardware(a):
    a.model.camera(WRIST_CAMERA).fovy[0] = FOV
    rig = Rig.from_arena(a)
    module = board.Clear(a)
    faults = module.at(a.joints.copy())
    assert not faults and np.max(module.joints_retained()) < .001
    m = a.model
    c = m.body(board.CAMERA_BODY)
    b = m.body('learner_wrist_camera_mount')
    blade = m.geom(BLADE).id
    receipt = dict(lens_fovy=rig.wrist.lens.fovy, module_g=float(1000*(c.mass[0]+b.mass[0])),
                   board_axes=board.matrix(c.quat).tolist(), aperture=c.pos.tolist(),
                   blade_grip_m=min(module.dist(blade,j) for j in module.others),
                   blade_module_m=min(module.dist(blade,j) for j in module.refs))
    return rig, receipt


@contextmanager
def env(core):
    with board.builder(SPEC):
        C.S.C.worker([core])
    a, (wide, _, stride, low, high) = C.S.M.WORLD[0]
    a.max_steps = 10000
    rig, hardware_info = hardware(a)
    camera = StereoRenderer(a)
    camera.cameras[1].fixedcamid = a.model.camera(WRIST_CAMERA).id
    try:
        with patch.object(C.S.M.C.core, 'draw', C.source.E.W.A.DRAW):
            yield (a,camera,wide,rig,rig.wrist,(stride,low,high)), hardware_info
    finally:
        camera.close()
        C.S.M.WORLD[1].__exit__(None,None,None)
        C.S.C.BACKEND[0].__exit__(None,None,None)


def drop(view, source, seed, hardware_info):
    with board.builder(SPEC):
        w = bounce.V.WristWorld(view=view)
    try:
        # Preserve the physically same exterior location and lens across tasks.
        left = CAMERAS['left'][0]
        for name in ('pos','quat','fovy'):
            getattr(w.arena.model.camera(left),name)[:] = getattr(source.model.camera(left),name)
        rig, info = hardware(w.arena)
        for name in ('aperture','board_axes','module_g','lens_fovy'):
            np.testing.assert_allclose(hardware_info[name],info[name])
        w._wrist = rig.wrist
        if view=='hybrid':
            w._lenses = {'left':rig.fixed['left']}
        motor = bounce.M.Oscillator(w.limits, bounce.W.CENTER, bounce.W.RISE)
        rec = bounce.B.play(w,motor,seed,150)
        return dict(score=w.score, controls=w.ticks, observed=sum(h[0] is not None for h in rec['history']),
                    censored=rec['censored'], tape=rec)
    finally:
        w.close()


def run(core):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with env(core) as (venue, info):
        records = {}
        for view in ('wrist','hybrid'):
            d = drop(view,venue[0],p['bounce_seed'],info)
            print(view,'bounce',d['score'],d['observed'],d['controls'],flush=True)
            trials = []
            motor = table.player.OnlinePlayer()
            for i in p['test']:
                # TT1052 stale disables calibration here. Its model receives the
                # new surveyed pose, so the role here is calibrated by survey.
                r = table.live(venue,'wrist' if view=='wrist' else 'stale',
                               i,motor,table.E.Registration())
                print(view,i,r['score'],r['stats'],flush=True)
                trials.append(r)
            records[view] = dict(drop=d,tt=trials)
            _write(ROOT/'runs.json.gz',dict(protocol=_hash(PLAN),hardware=info,records=records))
        result = {view:dict(drop={k:v for k,v in rec['drop'].items() if k!='tape'},
                            tt=[dict(score=r['score'],stats=r['stats']) for r in rec['tt']])
                  for view,rec in records.items()}
        _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),hardware=info,results=result,
                                        runs=_hash(ROOT/'runs.json.gz')))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('design','run'))
    parser.add_argument('--core',type=int,default=3)
    args = parser.parse_args()
    design() if args.stage=='design' else run(args.core)
