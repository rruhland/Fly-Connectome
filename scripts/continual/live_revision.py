"""CL486. Early optical feedback in full games after short observation histories."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import reply_value as prior, packet_revision as revise
from .reply_value import base, game, replay, digest

ROOT = Path('artifacts/cl486_live_revision')
ROLES = ('online', 'unit', 'reset')


class Player(prior.Player):
    def __init__(self, mode, train):
        super().__init__('frozen', train)
        self.mode = mode
        self.gain = revise.Gain()
        self.inward = 0

    def cue(self, h, sign):
        super().cue(h, sign)
        self.entry = dict(length=self.inward, gain=self.gain.read(), changed=False)
        self.evidence = None

    def command(self, x, q, ref):
        j = len(self.track)
        self.track.append(x)
        if j == revise.K:
            delta, weight = revise.change(self.track[0], x)
            self.evidence = weight*delta
            self.entry.update(delta=delta.tolist(), weight=weight)
            if self.entry['length'] <= 4:
                gain = 1. if self.mode == 'unit' else self.gain.read()
                revised = revise.revise((self.keys, self.values), self.key,
                                        self.commands, delta, gain*weight)
                self.entry['changed'] = not np.array_equal(revised, self.commands)
                self.commands = revised
        if self.evidence is not None and 'later' not in self.entry:
            sample = revise.cam.measurement(self.track)
            if sample is not None:
                assert sample[0] == j
                self.entry.update(later=sample[1].tolist(), learned_at=j)
                if self.mode != 'unit':
                    self.gain.update(self.evidence, sample[1]-self.f)
                    self.memory.n += 1
        return self.commands[j] if j < len(self.commands) else np.zeros(5)


class Rally(prior.Rally):
    def __init__(self, role, train):
        self.player = Player(role, train)

    def begin(self, sign):
        super().begin(sign)
        if self.player.mode == 'reset':
            self.player.gain = revise.Gain()
            self.player.memory.n = 0

    def point(self):
        self.player.inward = 0
        super().point()

    def step(self, receipt, x, q, ref):
        p = self.player
        p.inward = p.inward+1 if x is not None and x[4] < -.85 else 0
        n = len(self.requests)
        u = super().step(receipt, x, q, ref)
        if n < len(self.requests):
            self.requests[-1]['revision'] = p.entry
        return u


@contextmanager
def context():
    write = base._write
    def save(path, data):
        for f in (*prior.WARM, Path(prior.earlier.__file__), Path(prior.__file__),
                  Path(__file__), Path(revise.__file__), Path(revise.flight.__file__),
                  Path(revise.cam.__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path, data)
    with patch.object(game.allocation, 'ALLOCATION', prior.ALLOCATION), patch.multiple(
            base, ROOT=ROOT, ROLES=ROLES, Rally=Rally, _write=save), base.context(), patch.object(
                base.Episodes, 'read', lambda self, k: np.zeros((46, 5))):
        yield


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.run if slot < 4 else replay.run)(slot%4)
