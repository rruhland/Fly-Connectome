"""CL1560. Remove within- or between-attempt arm learning on active releases."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import flight_switch as run
from .flight_switch import job, FRAME

ROOT = Path('artifacts/cl1560_exchange_credit')
PLAYERS = ('instant', 'reset', 'fixed')


def path(g, player):
    if player == 'instant':
        return run.path(g, 'both', 'zero')
    return ROOT / f'{player}-{g}.json.gz'


@contextmanager
def setup(g, player, frames, contacts):
    assert player in PLAYERS
    original = job.condition
    target = path(g, player)

    def replace(group, clock, role, receipts):
        assert group == g and clock == FRAME and role == 'instant'
        return original(group, clock, player, receipts)

    with (patch.object(job, 'condition', replace),
          patch.object(run, 'path', lambda g, panel, mode: target),
          run.condition(g, 'both', 'zero', frames, contacts) as src):
        yield src


def generate(g):
    files = [ROOT / 'PROTOCOL.md', Path(__file__), run.ROOT / 'results.json']
    for p, h in json.loads(files[-1].read_bytes())['pins'].items():
        assert job.base.digest(p) == h
        files.append(Path(p))
    data = {}
    for player in PLAYERS[1:]:
        target = path(g, player)
        assert not target.exists()
        frames, contacts = [], []
        with setup(g, player, frames, contacts) as src:
            src.play.generate(g)
        assert len(frames) == len(run.OFFERS) and contacts
        data[player] = dict(frames=frames, contacts=contacts)
        files.append(target)
        print(g, player, job.base.cpu(), flush=True)
    with (ROOT / f'cost-{g}.json').open('x') as out:
        json.dump(dict(cpu=job.base.cpu(), pins=job.law.source.pins(files), receipts=data), out)
        out.write('\n')


if __name__ == '__main__':
    generate(int(sys.argv[1]))
