"""Learn one wrist angle from table tennis and apply it unchanged to two tasks."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1057_clear_fixture as pilot
from .tt4_transfer_trial import _read, _write, _hash

B = pilot.brace
both = B.both
C = both.C
E = C.eye
ROOT = Path('artifacts/tt1059_shared_calibration')
PLAN = ROOT/'protocol.json'


def initial(wrist):
    """The installer knows the aperture, points roughly at the gripper center
    and guesses image horizontal from two gripper axes. Discard actual mount.
    """
    p = np.asarray(both.SPEC['aperture'])
    z = p / np.linalg.norm(p)
    y = np.cross(z, [-1.,0.,1.])
    y /= np.linalg.norm(y)
    return wrist.remount(p, np.column_stack([np.cross(y,z), y, z]))


@dataclass(frozen=True)
class Calibrated:
    nominal: object
    memory: E.Registration

    def at(self, q):
        return self.memory.at(self.nominal.at(q))


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(pilot.PLAN)
    files = [Path(__file__), C.game(0), C.game(1), pilot.PLAN, pilot.ROOT/'summary.json',
             Path(E.__file__), Path(C.__file__), Path(both.table.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p['practice'] = [0,1]
    p['method'] = ('Use the TT1057 clear grasp and unchanged 134 degree physical '
        'lens and left location. Estimate the unknown optical orientation from '
        'TT1051 first two practice command prefixes using RGB and encoders at 30 Hz. '
        'Nominal view points to gripper origin with horizontal projected from '
        '[-1,0,1]. No new angle measurements or fits in either deployment. Compare '
        'to that nominal orientation frozen and to the previous surveyed TT1057 '
        'results. Same two historical TT starts and one drop, same earlier motor '
        'checkpoints, control limits and caps. Carry a learned sensor across tasks.')
    _write(PLAN,p)


def practice(venue, nominal, indices):
    a, renderer, _, rig, _, _ = venue
    memory = E.Registration()
    for i in indices:
        pt = C.point(i)
        with C.S.C.NEAR.local.partner.enabled([]):
            a.launch(pt['shot'],card=pt['card'])
            a.partner.reset(seed=pt['card']['seed'])
            for t,u in enumerate(pt['actions'][:120]):
                if not t%2:
                    q = a.joints.copy()
                    frames = C.capture(renderer)
                    memory.observe(rig.fixed['left'], nominal.at(q),
                                   E.native_ball_pixels(frames['left']),
                                   E.native_ball_pixels(frames['wrist']))
                end, cap, _ = C.O.advance(a,u)
                assert not cap
                if end:
                    break
    return memory


def drop(view, source, lens, left, seed):
    with B.board.builder(both.SPEC):
        w = both.bounce.V.WristWorld(view=view)
    try:
        w.arena.model.camera(both.WRIST_CAMERA).fovy[0] = both.FOV
        key = both.CAMERAS['left'][0]
        for name in ('pos','quat','fovy'):
            getattr(w.arena.model.camera(key),name)[:] = getattr(source.model.camera(key),name)
        # Use the same learned model, including the arm link survey, as at the table.
        w._wrist = lens
        w._lenses = {'left':left} if view=='hybrid' else {}
        motor = both.bounce.M.Oscillator(w.limits, both.bounce.W.CENTER, both.bounce.W.RISE)
        return both.bounce.B.play(w,motor,seed,150)
    finally:
        w.close()


def run(core):
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    with (pilot.grip.longer_neck(),patch.object(B.board,'drawing',B.drawing),
          both.env(core) as (venue, hardware)):
        assert hardware==_read(pilot.ROOT/'summary.json')['hardware']
        a, renderer, wide, rig, _, limits = venue
        nominal = initial(rig.wrist)
        inputs = a, renderer, wide, E.Rig({'left':rig.fixed['left']}, None), nominal, limits
        memory = practice(venue, nominal, p['practice'])
        _write(ROOT/'calibration.json',memory.checkpoint())
        runs, scores = {}, {}
        for mode, fit in (('learned',memory), ('nominal',E.Registration())):
            lens = Calibrated(nominal, fit)
            before = fit.checkpoint()
            for view in ('wrist','hybrid'):
                role = mode+'-'+view
                bounce = drop(view, a, lens, rig.fixed['left'], p['bounce_seed'])
                count = sum(v[0] is not None for v in bounce['history'])
                print(role,'bounces',bounce['trial']['score'],count,flush=True)
                motor = both.table.player.OnlinePlayer()
                tt = []
                for i in p['test']:
                    # The 'stale' TT1052 switch disables adaptation, locking the supplied fit.
                    r = both.table.live(inputs,'wrist' if view=='wrist' else 'stale',i,motor,fit)
                    tt.append(r)
                    print(role,i,r['score'],flush=True)
                assert before==fit.checkpoint()
                runs[role] = dict(drop=bounce,tt=tt)
                scores[role] = dict(drop=bounce['trial']['score'], observed=count,
                                    ticks=bounce['trial']['ticks'], censored=bounce['censored'],
                                    tt=[r['score'] for r in tt])
                _write(ROOT/'runs.json.gz',dict(protocol=_hash(PLAN),runs=runs))
        # Independent orientation error is evaluated only when all trials have ended.
        q = a.joints.copy()
        errors = [C.grade_error(fit,rig,nominal,q) for fit in (E.Registration(),memory)]
        print(errors, scores)
        _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), runs=_hash(ROOT/'runs.json.gz'),
            calibration=_hash(ROOT/'calibration.json'), pairs=memory.count, degrees=errors, scores=scores))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('design','run'))
    parser.add_argument('--core',type=int,default=4)
    args = parser.parse_args()
    design() if args.stage=='design' else run(args.core)
