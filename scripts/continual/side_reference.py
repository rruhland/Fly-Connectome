"""CL1598. Project accepted motion against an early steady side-camera scale."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import size_play as run

ROOT = Path('artifacts/cl1598_side_reference')
PANEL = 'locked'
MODES = ('corrected', 'raw')


class Reference:
    """A side-only scale suggestion. Never decides whether to produce a packet."""
    def __init__(self):
        self.buffer = []
        self.held = None
        self.ratio = None

    def see(self, stamp, ball, face):
        if self.held is not None or self.ratio is not None:
            return
        if not ball or not face or abs(ball[0]-face[0]) >= .75*face[2]:
            self.buffer.clear()
            return
        self.buffer.append((stamp, *ball))
        self.buffer = self.buffer[-5:]
        if len(self.buffer) < 5:
            return
        times, x, y, r = zip(*self.buffer)
        radius = median(r)
        if (0 < times[-1]-times[0] <= .20 and radius >= 10. and
                max(max(x)-min(x), max(y)-min(y)) < .18*radius):
            self.held = radius

    def apply(self, lock, packet):
        if self.ratio is None and lock is not None:
            self.ratio = float(lock[2]/self.held) if self.held else 1.
        if packet is None:
            return None
        if self.ratio is None:
            raise ValueError('Unexpected packet before the original lock')
        return {k: v*self.ratio if k in ('y','z','vy','vz') else v for k, v in packet.items()}


@contextmanager
def condition(mode):
    from . import flexible_desk
    if mode not in MODES:
        raise ValueError('Unknown measurement mode')

    class Project(flexible_desk.Vision):
        def __init__(self):
            super().__init__()
            self.suggestion = Reference()

        def observe(self, view, wrist):
            self.suggestion.see(view['stamp'], view['ball'], view['face'])
            p = super().observe(view, wrist)
            return self.suggestion.apply(self.lock, p)

    with (patch.object(flexible_desk, 'Vision', Project),
          run.raw_size() if mode == 'raw' else nullcontext()):
        yield


def main():
    for g in range(4):
        for mode in MODES:
            path = ROOT/mode
            path.mkdir(exist_ok=True)
            if not run.altered(path, PANEL, g).exists():
                destination = run.altered(path, PANEL, g)
                with patch.object(run, 'altered', lambda *_: destination):
                    run.generate(ROOT, PANEL, g, lambda: condition(mode), [Path(__file__)])


if __name__ == '__main__':
    main()
