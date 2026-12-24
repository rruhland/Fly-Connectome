"""CL930. Direct continuous preparation and contact on live public observations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import intercept_games as previous, joint_pace as pace, pace_games_deck as deck
from .intercept_games import game, base, train, digest, motor
from .pace_games_deck import ROOT, DECK

ROLES = ('carry', 'original', 'fixed', 'cold')
PRACTICE = previous.ROOT/'carry/live-3.json.gz'
Earlier = previous.Rally


def practice(games, bank):
    samples = []
    for g in games:
        p, = g['points']
        obs = p['obs']
        for a, b in zip(g['requests'], g['requests'][1:]):
            t = b['tick']
            credit = next(k for k in range(a['tick']+1, t+1) if obs[k][0])
            at, key = pace.vision.read(((obs[k][1], k == t) for k in range(credit, t+1)), 0)
            if key is not None:
                idx, w = motor.address(bank[0], np.array(b['choice']['f']))
                samples.append((key, pace.approach(w@bank[1][idx], b['clock'], t-credit-at)))
    return samples


class Player(previous.Player):
    def __init__(self, role, earlier, bank, samples):
        super().__init__('carry', earlier, bank)
        self.condition = role
        self.samples = list(samples) if role in ('carry', 'fixed') else []
        self.preparing = False

    def prepare(self, x, ref):
        if not self.preparing:
            self.packet = np.array(x)/pace.vision.SCALE
            self.rate = pace.vision.predict(self.samples, self.packet)
            self.start = ref[:5].copy()
            self.lead = 0
            self.preparing = True
        self.lead += 1
        u, _, self.velocity = pace.begin(self.rate, self.lead, self.start, self.bank.limits)
        return u[-1]

    def cue(self, h, sign):
        self.moving = self.preparing
        self.preparing = False
        super().cue(h, sign)
        if self.moving:
            self.entry['pace'] = dict(n=len(self.samples), lead=self.lead, rate=self.rate.tolist())
            if self.condition in ('cold', 'carry'):
                self.samples.append((self.packet, pace.approach(self.code, self.clock, self.lead)))

    def direct(self, key):
        if not self.moving:
            return super().direct(key)
        idx, w = motor.address(self.acquired[0], key[:6])
        self.code = w@self.acquired[1][idx]
        return pace.finish(self.code, key[2]*60., self.start, self.origin, self.velocity, self.bank.limits)


class Rally(Earlier):
    def __init__(self, role, earlier, bank, samples):
        self.player = Player(role, earlier, bank, samples)

    def point(self):
        self.player.preparing = False
        super().point()

    def step(self, receipt, x, q, ref):
        cmd = super().step(receipt, x, q, ref)
        p = self.player
        if self.fired and self.waiting and p.condition != 'original':
            if p.preparing or (x is not None and x[4] < -.85 and not np.any(abs(cmd) > 1.e-8)):
                return p.prepare(x, ref)
        return cmd


@contextmanager
def context():
    files = {Path(m.__file__) for m in (deck, pace, pace.vision, previous, motor)}
    files.add(Path(__file__))
    games = train.load(PRACTICE, files)['games']
    assert {p['card']['id'] for g in games for p in g['points']}.isdisjoint(
        map(int, train.load(DECK, files)['deck']['fingerprints']))

    def build(role, earlier, bank):
        return Rally(role, earlier, bank, practice(games, bank))

    write = base._write

    def save(path, data):
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path, data)

    with patch.multiple(previous, ROOT=ROOT, DECK=DECK, ROLES=ROLES, Rally=build), patch.object(
            base, '_write', save), previous.context():
        yield


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    with context():
        game.run(int(sys.argv[1]))
