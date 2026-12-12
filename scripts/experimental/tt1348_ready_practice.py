"""Select a visible waiting pose from public RGB, with no ball state or score labels."""
from pathlib import Path

import numpy as np

from . import tt1347_wrist_panel as panel
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1348_ready_practice')
PLAN = ROOT/'protocol.json'
FIT = ROOT/'pose.json'
C, rig = panel.C, panel.rig
# Pan, wrist pitch and wrist roll, in radians from the initial ready reference.
POSES = [(0., 0., 0.), (0., 0., .18),
         *[(p, 0., 0.) for p in (.16, -.16, .3, -.3)],
         *[(0., 0., r) for r in (.34, .52, -.2, -.4)],
         (0., -.2, 0.), (0., -.36, 0.), (.15, 0., .15), (-.15, 0., -.15)]
AXES = np.array([0, 3, 4])


def adjust(command, home, reference, limits, pose):
    stride, lo, hi = (x[AXES] for x in limits)
    target = np.clip(home + pose, lo, hi)
    command[AXES] = np.clip((target - reference[AXES])/stride, -.8, .8)
    return command


class Look(panel.phase.L.player.OnlinePlayer):
    def __init__(self, pose, *args, **kwargs):
        self.pose = np.asarray(pose)
        super().__init__(*args, **kwargs)

    def begin_point(self):
        super().begin_point()
        self.home = None

    def step(self, optical, q, reference):
        if self.home is None:
            self.home = np.asarray(reference)[AXES]
        u = super().step(optical, q, reference)
        if self.move is None and not self.waiting:
            return adjust(u, self.home, reference, self.motor.limits, self.pose)
        return u


def key(row):
    # Maximize the worst opening then total visible frames. Prefer less motion on ties.
    counts = [sum(n > 0 for n in sizes) for sizes in row['areas']]
    return min(counts), sum(counts), -float(np.linalg.norm(row['pose']))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), panel.PLAN, *(panel.path(k, i) for i in range(4) for k in panel.ROLES)]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        poses=POSES, ticks=list(range(44, 70, 2)), method='After the null TT1347 test, '
        'practice 14 waiting alignments on the first 70 commands of the four '
        'historical TT1170 starts. No strokes during practice. Count native RGB ball '
        'components on exposures 44 to 68. Prefer the best minimum visibility, then '
        'total, then smallest joint displacement. No position labels or return '
        'outcomes for selection. Freeze the winner for closed-loop play.'))


def checked():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    return p


def practice(env, deck, i, pose, ticks):
    a, _, _, _, _, limits = env
    stride, lo, hi = limits
    ref = np.asarray(_read(C.S.C.NEAR.source.PLAN)['ready'])
    home = ref[AXES]
    card, shot = rig.T.match.serve(deck, i, 0)
    sizes = []
    with C.S.C.NEAR.local.partner.enabled([]):
        a.launch(shot, card=card)
        a.partner.reset(seed=card['seed'])
        for t in range(70):
            if t in ticks:
                sight = C.eye.native_ball_pixels(a.render_wrist())
                sizes.append(0 if sight is None else sight.area)
            u = adjust(np.zeros(6), home, ref, limits, pose)
            end, cap, _ = C.O.advance(a, u)
            assert not end and not cap
            ref = np.clip(ref + stride*u, lo, hi)
    return sizes


def run():
    if not PLAN.exists():
        design()
    assert not FIT.exists()
    deck, games = panel.checked()
    p = checked()
    rows = []
    with rig.setup(0, 'common134') as (env, _):
        for pose in p['poses']:
            if rig.cpu() > 50:
                raise rig.Limit
            areas = [practice(env, deck, i, pose, p['ticks']) for i in range(len(games))]
            row = dict(pose=pose, areas=areas)
            rows.append(row)
            print(pose, key(row), rig.cpu(), flush=True)
    selected = max(rows, key=key)
    _write(FIT, dict(protocol=_hash(PLAN), rows=rows, pose=selected['pose']))
    print('selected', selected['pose'], key(selected), flush=True)


if __name__ == '__main__':
    run()
