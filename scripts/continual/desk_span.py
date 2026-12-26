"""CL1546. Diagnostic release distribution under paired public exposure clocks."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import stopping_play as job

ROOT = Path('artifacts/cl1546_desk_span')
FIRST = 154601
HEIGHTS = np.random.default_rng(154600).integers(211, 259, size=(4, 9)).tolist()
PLAYERS = ('constant', 'instant', 'fixed', 'base')


def launch(seed):
    rng = np.random.default_rng(1546000+seed)
    return -rng.uniform(.036, .106), np.r_[-rng.uniform(23., 36.), rng.uniform(-4., 4., 2)]


def level(g, j):
    if j == 8:
        return None
    return (.46, .69)[bool(g % 2) ^ (j in (1, 2))]


def path(g, clock, player):
    return ROOT/f'{clock}-{player}-{g}.json.gz'


def mode(player):
    return 'instant' if player=='constant' else player


@contextmanager
def config(player):
    assert player in PLAYERS
    law = (lambda g, j: None if j==8 else .62) if player=='constant' else level
    with patch.multiple(job, FIRST=FIRST, HEIGHTS=HEIGHTS, style=lambda g, j: 'held' if j==8 else 'inward',
                        level=law, launch=launch, path=lambda g,c,m:path(g,c,player)):
        yield


def generate(g):
    files = [Path(__file__), ROOT/'PROTOCOL.md', Path(job.__file__), job.JS, Path(job.base.__file__),
             Path(job.camera.__file__), Path(job.host.__file__), job.law.response.PRIOR]
    receipts = {}
    for clock in job.CLOCKS:
        receipts[clock] = {}
        for player in PLAYERS:
            target = path(g, clock, player)
            assert not target.exists()
            batch = []
            with config(player), job.condition(g, clock, mode(player), batch) as run:
                run.play.generate(g)
            assert len(batch)==len(job.OFFERS)
            receipts[clock][player] = batch
            files.append(target)
            print(clock, player, g, job.base.cpu(), flush=True)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(pins=job.law.source.pins(files), receipts=receipts, cpu=job.base.cpu()), f)
        f.write('\n')


if __name__=='__main__':
    generate(int(sys.argv[1]))
