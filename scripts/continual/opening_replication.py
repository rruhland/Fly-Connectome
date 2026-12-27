"""CL1684. Replicate the shared opening comparison without refitting."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import shared_opening as actor, opening_tree_score as score
from .shared_opening import active

ROOT = Path('artifacts/cl1684_opening_replication')
FIRST = 168401
HEIGHTS = np.random.default_rng(168400).integers(211,259,(4,9)).tolist()
ANGLES = tuple((v,v) for v in (3.35,-3.2,-2.95,2.75))
AGE = (.015,-.005,.025,.010)
MODES = active.MODES
src = active.src


def level(g,j):
    return None if j==8 else (.62,.78)[(g in (1,2))^(j in (2,3))]


def placement(g):
    rng = np.random.default_rng(1684100+g)
    return rng.uniform(-.006,.006),rng.uniform(-.006,.006),rng.uniform(-2.5,2.5)


def path(g,k):
    return ROOT/f'{k}-{g}.json.gz'


@contextmanager
def config():
    original = active.condition
    @contextmanager
    def reseed(g,mode,receipts,log=None):
        with original(g,mode,receipts,log) as sim:
            offers = [(key,(side,168400+g),hand,offset)
                      for key,(side,_),hand,offset in sim.play.offers(g)]
            with patch.object(sim.play,'offers',lambda _:offers):
                yield sim
    with (patch.multiple(active,ROOT=ROOT,JS=actor.JS,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,
                         AGE=AGE,placement=placement,level=level,condition=reseed),
          patch.object(score,'ROOT',ROOT)):
        yield


def lock():
    files = [actor.ROOT/'fit.json',actor.JS,Path(__file__),Path(score.__file__),Path(active.__file__)]
    d = json.loads(files[0].read_bytes())
    assert src.pins(list(map(Path,d['pins'])))==d['pins'] and 'children' not in d['tree']
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(tree=d['tree'],no_memory=d['tree'],threshold=d['threshold'],pins=src.pins(files)),f)
        f.write('\n')


if __name__=='__main__':
    if sys.argv[1:]==['lock']:
        lock()
    else:
        with config():
            if len(sys.argv)==3:
                active.generate(int(sys.argv[1]),sys.argv[2])
            elif len(sys.argv)==2:
                score.block(int(sys.argv[1]))
            else:
                score.finalize()
