"""CL909. Direct memory in complete games, with matched optical controls."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import intercept_memory as motor, intercept_memory_trials as train, intercept_games_deck as deck
from . import live_revision as live
from .live_revision import prior, game, base, replay, digest, revise
from .intercept_games_deck import ROOT, DECK

ROLES = ('rolling', 'initial', 'unit', 'carry')


class Player(live.Player):
    def __init__(self, role, earlier, bank):
        super().__init__(role, earlier)
        self.acquired = bank

    def cue(self, h, sign):
        self.origin = h['ref'][:5].copy()
        super().cue(h, sign)

    def direct(self, key):
        return motor.read(self.acquired, key[:6], self.origin, self.bank.limits)

    def command(self, x, q, ref):
        j = len(self.track)
        self.track.append(x)
        if j == revise.K and self.mode != 'initial':
            delta, weight = revise.change(self.track[0], x)
            self.evidence = weight*delta
            self.entry.update(delta=delta.tolist(), weight=weight)
            if self.entry['length'] <= 4:
                gain = 1. if self.mode == 'unit' else self.gain.read()
                df = gain*self.evidence
                if np.any(df) and self.f[2]+df[2] > 0.:
                    new = self.direct(self.f+df)
                    new[j:2*j] += (new[:j]-self.commands[:j]).mean(0)
                    new[:j] = self.commands[:j]
                    new = np.clip(new, -.8, .8)
                    self.entry['changed'] = not np.array_equal(new, self.commands)
                    self.commands = new
        if self.evidence is not None and 'later' not in self.entry:
            sample = revise.cam.measurement(self.track)
            if sample is not None:
                assert sample[0] == j
                self.entry.update(later=sample[1].tolist(), learned_at=j)
                if self.mode == 'carry':
                    self.gain.update(self.evidence, sample[1]-self.f)
                    self.memory.n += 1
        return self.commands[j] if j < len(self.commands) else np.zeros(5)


class Rally(live.Rally):
    def __init__(self, role, earlier, bank):
        self.player = Player(role, earlier, bank)


@contextmanager
def context():
    files = {Path(__file__), Path(deck.__file__), Path(train.__file__), Path(motor.__file__),
             Path(train.practice.fit.__file__), Path(train.motion_attention.__file__)}
    bank, excluded, _ = train.training(files)
    roster = train.load(DECK, files)['deck']
    assert excluded.isdisjoint(map(int, roster['fingerprints']))

    def build(role, earlier):
        if role == 'rolling':
            return live.Rally('online', earlier)
        return Rally(role, earlier, bank)

    write = base._write

    def save(path, data):
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path, data)

    with patch.object(prior, 'ALLOCATION', DECK), patch.multiple(
            live, ROOT=ROOT, ROLES=ROLES), patch.object(base, '_write', save), live.context(), patch.object(
            base, 'Rally', build):
        yield


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.run if slot < 4 else replay.run)(slot % 4)
