"""CL1680. Ablate all early splits while retaining late revision and body feedback."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import opening_tree as fit, opening_tree_play as active

ROOT = Path('artifacts/cl1680_shared_opening')
JS = Path(__file__).with_suffix('.cjs')
MODES = ('carry','reset','fixed')


def learn():
    files = [Path(__file__),Path(fit.__file__),Path(active.__file__),ROOT/'PROTOCOL.md',
             fit.ROOT/'PROTOCOL.md',fit.ROOT/'ACTIVE.md',fit.ROOT/'fit.json']
    x,late,n = fit.samples(files)
    tree = fit.fit(x,late,fit.utility(n),cols=())
    d = dict(tree=tree,threshold=fit.RATIO,cpu=fit.ref.job.cpu(),pins=fit.src.pins(files))
    with (ROOT/'fit.json').open('x') as f:
        json.dump(d,f,allow_nan=False)
        f.write('\n')
    print(tree)


def role(mode):
    assert mode in MODES
    return 'tree' if mode=='carry' else mode


@contextmanager
def condition():
    with patch.multiple(active,ROOT=ROOT,JS=JS):
        yield


def path(g,mode):
    with condition():
        return active.path(g,role(mode))


if __name__=='__main__':
    if len(sys.argv)==1:
        learn()
    else:
        with condition():
            active.generate(int(sys.argv[1]),role(sys.argv[2]))
