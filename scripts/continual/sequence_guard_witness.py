"""CL1930. After scoring, independently replay the exceptional archived run."""
import json
from pathlib import Path
import sys

from . import fresh_effort_witness as separate, sequence_guard_score as score
from .sequence_guard_score import ROOT, base, extension, cpu, pins, read

OUT = ROOT/'witness.json'


def run():
    assert not OUT.exists()
    prior = base.path('fixed', 0)
    ready = read(prior)['ready']
    panel = read(extension.OUT)
    row = panel['rows'][13]
    assert row['source'] == 'native' and row['count'] == 43
    game = panel['changed']['13']
    descriptor = separate.inspect(game, ready)
    files = {Path(__file__), Path(separate.__file__), extension.OUT, prior}
    with separate.court(ready, 0., float('inf')) as (locked, repeat):
        proofs = repeat(game)
        files.update(map(Path, locked))
    separate.check_points(game, proofs)
    with OUT.open('x') as f:
        json.dump(dict(i=13, returns=game['returns'], proof=proofs, descriptor=descriptor,
                       pins=pins(files), cpu=cpu()), f, indent=2)
        f.write('\n')
    print(descriptor['steps'], game['returns'], sum(p['contacts'] for p in proofs), cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
