"""CL473. Re-express the learned table law in the current arm frame."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import six_seconds as test

ROOT = Path('artifacts/cl473_free_posture')
ROLES = ('free', 'static', 'cold', 'frozen')


class Free(test.snapshot.reciprocal.Player):
    def __init__(self, original, moving):
        limits = np.stack((original.stride, original.lo, original.hi))
        super().__init__(original.arm, limits, original.model, original.effect, original.learn)
        self.moving = moving

    def step(self, x, q):
        if self.tick and self.moving:
            ref = self.ref
            self.begin(q)
            self.ref = ref
        return super().step(x, q)

    def read(self, q):
        # Express the command as an increment without returning to the release pose.
        self.rest = self.ref
        return super().read(q)


def build(role, base=None, factor=None):
    bus = test.snapshot.restore(slow=True, frozen=role == 'frozen')
    if role == 'cold':
        bus.player.model = test.snapshot.achieved_motion.Policy(bus.player.model.stride)
    bus.player = Free(bus.player, role != 'static')
    return test.interface.Limited(bus, False).step


def run(slot):
    from . import achieved_drop as base
    write = base._write

    def save(path, data):
        for f in (Path(test.__file__), Path(__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path, data)
    with patch.multiple(test, ROOT=ROOT, ROLES=ROLES, build=build), patch.object(base, '_write', save):
        test.run(slot)


if __name__ == '__main__':
    run(int(sys.argv[1]))
