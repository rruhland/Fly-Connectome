"""CL1572. Toggle the learned action once. Preserve all real-time updates."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import settle_credit as run
from .settle_credit import motor, job

ROOT = Path('artifacts/cl1572_credit_horizon')


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def path(g, j):
    return ROOT/f'group-{g}-offer-{j}.json.gz'


def length(j):
    return min(6,j+2)


@contextmanager
def fork(g,j,receipts):
    selector = run.selector
    index = None

    def compare(marks,model,memory,player):
        assert player=='base' and index is not None
        return selector(marks,model,memory,'always' if index==j else 'base')

    with (patch.object(run,'OFFERS',run.OFFERS[:length(j)]),
          patch.object(run,'selector',compare),run.setup(g,'base',receipts) as src):
        prior = src.play.episode
        @contextmanager
        def episode(engine,room,item,*args):
            nonlocal index
            index = item[0][-1]
            with prior(engine,room,item,*args) as record:
                yield record
        with patch.multiple(src.play,episode=episode,path=lambda k:path(g,j)):
            yield src


def produce(g):
    donor = run.ROOT/'results.json'
    files = [Path(__file__),ROOT/'PROTOCOL.md',donor]
    for p,h in json.loads(donor.read_bytes())['pins'].items():
        if ':' not in p:
            assert job.base.digest(p)==h
            files.append(Path(p))
    rows = read(run.path(g,'base'))
    batches = {}
    for j,old in enumerate(rows[:-1]):
        if old['estimate_rise'] is None:
            continue
        receipts = []
        target = path(g,j)
        assert not target.exists()
        with fork(g,j,receipts) as src:
            src.play.generate(g)
        recent = read(target)
        assert len(recent)==length(j) and recent[:j]==rows[:j]
        assert recent[j]['estimate_rise']['use']
        assert all(not (z['estimate_rise'] or {}).get('use') for z in recent[j+1:])
        batches[j] = receipts
        files.append(target)
        print('proof',g,j,job.base.cpu(),flush=True)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(pins=motor.src.pins(files),cpu=job.base.cpu(),receipts=batches),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    produce(int(sys.argv[1]))
