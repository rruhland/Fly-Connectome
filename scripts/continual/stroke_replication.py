"""CL914. Controlled replication with and without a practiced optical prior."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import intercept_games as previous, stroke_replication_deck as deck
from .intercept_games import game, base, digest, revise, train
from .stroke_replication_deck import ROOT, DECK

ROLES = ('carry', 'reset', 'fixed', 'continue')
PRACTICE = previous.ROOT/'carry/live-3.json.gz'
Earlier = previous.Rally


def fit(games):
    gain = revise.Gain()
    n = 0
    for g in games:
        for r in g['requests']:
            row = r['revision']
            assert row['gain'] == gain.read() and r['history'] == n
            if 'later' in row:
                gain.update(row['weight']*np.array(row['delta']), np.subtract(row['later'], r['choice']['f']))
                n += 1
        assert n == g['history']
    return gain, n


class Player(Earlier):
    def __init__(self, role, earlier, bank, gain, n):
        if role not in ROLES:
            raise ValueError(role)
        super().__init__('fixed' if role == 'fixed' else 'carry', earlier, bank)
        self.reset = role == 'reset'
        if role in ('fixed', 'continue'):
            vars(self.player.gain).update(vars(gain))
            self.player.memory.n = n

    def begin(self, sign):
        if self.reset:
            self.player.gain = revise.Gain()
            self.player.memory.n = 0
        super().begin(sign)


@contextmanager
def context():
    files = {Path(__file__), Path(deck.__file__)}
    games = train.load(PRACTICE, files)['games']
    gain, n = fit(games)
    assert {p['card']['id'] for g in games for p in g['points']}.isdisjoint(
        map(int, train.load(DECK, files)['deck']['fingerprints']))

    def build(role, earlier, bank):
        return Player(role, earlier, bank, gain, n)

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
