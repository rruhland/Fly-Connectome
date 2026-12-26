"""CL1452. One simulated alert error per independent branch."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import renew_motion as sim

ROOT = Path('artifacts/cl1452_edge_forks')
JOBS = (('cl1434','vision',3),('cl1434','vision',5),('cl1420','vision',5),('cl1434','frozen',1))


def generate(slot):
    panel,mode,last = JOBS[slot]
    group = 3
    with (patch.multiple(sim,SCRIPT='edge_forks',ROOT=ROOT/str(slot)),sim.condition(panel,mode) as run,
          run.setup(group)):
        (ROOT/str(slot)/panel/mode/'local').mkdir(parents=True,exist_ok=True)
        play = run.play
        iterator,base = play.offers,play.episode
        def offers(g):
            for j,item in enumerate(iterator(g)):
                if j>last:
                    break
                yield item
        @contextmanager
        def trial(engine,g,item,*args):
            index = item[0][-1]
            def shifted(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,alertOffset=.010 if index==last else 0.)
                return engine(header,sample)
            with base(shifted,g,item,*args) as result:
                yield result
        with patch.multiple(play,offers=offers,episode=trial):
            play.generate(group)


if __name__=='__main__':
    generate(int(sys.argv[1]))
