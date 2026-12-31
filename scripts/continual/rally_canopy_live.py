"""CL1969. One high reply, called with a public forecast at recovery +8."""
from pathlib import Path
import json

import numpy as np

from . import rally_canopy_calibrate as fit
from .rally_canopy_teacher import ROOT, pins, cpu, read, PRACTICE

BANK = ROOT/'player.npz'
INDEX = ROOT/'player.json'


def sources():
    from . import rally_canopy_transfer as trial
    return trial.required() | fit.files() | {Path(__file__), Path(trial.__file__), trial.PLAN,
                                             fit.PLAN, PRACTICE, Path(fit.old.__file__),
                                             Path(fit.motor.__file__),
                                             Path(fit.motor.renewed.__code__.co_filename),
                                             Path(fit.motor.ramp.__code__.co_filename)}


def save():
    """Prior acquisition only. Retain no evaluation histories in the deployable weights."""
    assert not BANK.exists() and not INDEX.exists()
    games = read(PRACTICE)['games']
    first, second, correction = fit.parameters()
    x, y = fit.practice(games)
    with BANK.open('xb') as file:
        np.savez_compressed(file, fx=first[0], fy=first[1][:, :12], rx=second[0], ry=second[1][:, :12],
                            correction=correction, x=x, y=y)
    files = sources() | {BANK}
    INDEX.write_text(json.dumps(dict(pins=pins(files), cpu=cpu()), indent=2)+'\n')


def load(files=None):
    base = json.loads(INDEX.read_bytes())['pins']
    if pins(base) != base:
        raise ValueError('prior changed')
    if files is not None:
        files.update({INDEX, *map(Path, base)})
    with np.load(BANK) as data:
        return (data['x'], data['y']), ((data['fx'], data['fy']), (data['rx'], data['ry']), data['correction'])


def use(hint):
    return hint is not None and hint[1] > 1.16


class High:
    """Begin before writing recovery +8. At the ordinary optical cue switch to command."""
    def __init__(self, models, ready, ref, previous, limits, hint):
        if not use(hint):
            raise ValueError('no early high forecast')
        forecast, bank = models
        self.arm = fit.Shared(ready[:5], ref[:5], previous[:5], np.asarray(limits)[:, :5],
                              forecast, (*bank, 'joint'), hint, False)
        self.branch = None
        self.packets = []
        self.revision = None

    def prepare(self, receipt, packet):
        if self.branch is not None:
            raise ValueError('already at cue')
        return self.arm.write(receipt, packet)

    def cue(self, f):
        if self.branch is not None:
            raise ValueError('duplicate cue')
        self.f = np.asarray(f)
        self.active = self.arm.cue(self.f)
        if self.active:
            self.branch = 'high_front' if self.arm.forward else 'high_rear'
            self.drive = self.arm.stroke(self.f, None, True)
        else:
            self.branch = 'high_rejoin'
            self.span = int(np.clip(60.*self.f[2]-9., 8., 23.))
            self.gap = (self.arm.ref-self.arm.ready)/self.arm.limits[0]
        return self.branch

    def command(self, packet, ordinary):
        """Include the cue packet on the first call. Use only the current ordinary command."""
        if self.branch is None:
            raise ValueError('no cue')
        k = len(self.packets)
        self.packets.append(packet)
        if not self.active:
            if abs(self.gap).max() < 1.e-10:
                return ordinary
            u = np.clip(ordinary-self.gap/max(1, self.span-k), -.8, .8)
            self.gap += u-ordinary
            return u
        if self.revision is None and k < 40:
            new = fit.motor.renewed(self.packets)
            if new is not None:
                assert new[0] == k
                self.revision = k
                self.drive = self.arm.stroke(self.f, None, True, new)
        return self.drive[k] if k < len(self.drive) else np.zeros(5)


if __name__ == '__main__':
    save()
