"""CL709. Separate the action label, internal controller and issued command."""
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch
import numpy as np
from . import native_optics as optics

ROOT = optics.ROOT
ROLES = ('reset', 'frozen', 'rotated', 'zero', 'issued', 'cold', 'aligned')
PANELS = ('cl694', 'cl692')


def train_target(joint, role, sent):
    # Joint.record copied the proposal to last and stacked it in row 5.
    # Mutating only the label keeps last, older and the desired path intact.
    y = joint.recent[-1][5]
    if role == 'zero':
        y.fill(0.)
    elif role == 'rotated':
        y[:] = np.roll(y, 1)
    elif role == 'issued':
        y[:] = sent
    else:
        raise ValueError(role)


def build(bank, view, role, make, *args):
    from . import second_encounter as trial
    if role == 'aligned':
        return trial.old.right.build(bank, view, role, make, *args)
    base = trial.build(bank, view, role, make, *args)
    if role in ('reset', 'frozen', 'cold'):
        return base

    def exchange(self, x, q):
        sent = base(x, q)
        train_target(self.player.model, role, sent)
        return sent

    return MethodType(exchange, base.__self__)


def instrument(parent):
    class Witness(parent):
        """Measure the just-completed motion of the blade at the impact point."""
        def watch(self, incoming):
            d = self.court.data
            t = float(d.time)
            center = d.geom_xpos[self.blade].copy()
            axes = d.geom_xmat[self.blade].reshape(3, 3).copy()
            before = len(self.impacts)
            result = super().watch(incoming)
            if len(self.impacts) > before:
                previous, origin, rotation = self.last_pose
                contact = next(c for c in d.contact if c.efc_address >= 0 and
                               self.ball in c.geom and self.blade in c.geom)
                offset = contact.pos - center
                velocity = (center - origin + offset - rotation @ (axes.T @ offset))/(t-previous)
                self.impacts[-1].update(face_vz=float(velocity[2]),
                                       face_normal=float(velocity @ axes[:, 2] * np.sign(axes[2, 2])))
            self.last_pose = t, center, axes
            return result
    return Witness


def setup(panel):
    from . import encounter_repeat as repeat
    if panel == 'cl694':
        return 'second_pooled', repeat.condition
    if panel == 'cl692':
        return 'first_pooled', repeat.trial.condition
    raise ValueError(panel)


def donor(panel, files):
    """Pool the archived commands, as in the public real-bouncing donor loader."""
    from . import shared_moments as body, second_encounter as trial
    old = trial.old
    control, expected = {'cl694': (old.repeat.CONTROL, (22, 74770)),
                         'cl692': (old.warm.CONTROL, (28, 95475))}[panel]
    files.update((control, Path(old.__file__), Path(old.warm.__file__), Path(old.repeat.__file__)))
    data = old.worker._read(control)
    assert all(old.digest(k) == v for k, v in data['pins'].items())
    bank = body.prior_map(files)
    _, g, b = bank.prior
    strokes = updates = 0
    games = data['games'][:8]
    assert len(games) == 8 and all(game['complete'] for game in games)
    for game in games:
        history = [(obs, u) for point in game['points']
                   for obs, u in zip(point['obs'], point['actions'], strict=True)]
        for request in game['requests']:
            assert request['history'] == updates
            joint = body.Joint(bank, 'carry')
            start = request['tick']
            for (_, x, q, ref), u in history[start:start + 46]:
                if x is not None and x[4] > .85:
                    break
                joint.observe(q, ref, True)
                joint.record(np.asarray(u[:5]))
            updates += joint.n
            strokes += 1
            bank.prior = joint.full(), joint.gram, joint.rhs
        assert updates == game['history']
    assert (strokes, updates) == expected
    gram = g + (bank.prior[1]-g)/strokes
    rhs = b + (bank.prior[2]-b)/strokes
    bank.prior = body.active.solve(gram, rhs), gram, rhs
    return bank


def run(slot):
    from . import second_encounter as trial, encounter_repeat as repeat
    from scripts.experimental import tt1091_simultaneous_contact as contact
    old = trial.old
    panel = PANELS[slot//4]
    source, condition = setup(panel)
    screen = old.worker._read(optics.SCREEN)
    assert screen['passed'] and all(old.digest(p) == v for p, v in screen['pins'].items())
    folder = ROOT/panel
    folder.mkdir(exist_ok=True)
    paths = set()
    bank = donor(panel, paths)

    def checkpoints(files):
        files.update((Path(__file__), Path(optics.__file__), optics.SCREEN, optics.PROFILE,
                      ROOT/'PROTOCOL.md', Path(trial.__file__), Path(repeat.__file__),
                      Path(trial.exchange.body.__file__)))
        files.update(paths)
        return {source: bank}, None

    def factory(banks, view, role, make, *args):
        return build(banks[source], view, role, make, *args)

    with (optics.stock(), patch.object(old.warm, 'warm', lambda _: bank),
          patch.object(contact, 'Simultaneous', instrument(contact.Simultaneous)),
          patch.multiple(old, ROOT=folder, ROLES=ROLES, condition=condition,
                         checkpoints=checkpoints, build=factory)):
        old.run(slot % 4)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
