"""CL674. Carry the primary CL673 library into active games."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import expanded_effects as library, follow_games as live

ROOT = Path('artifacts/cl674_expanded_games')
ROLES = live.ROLES
PRACTICE = [(m,m.ROOT) for m,_ in library.pool.panel.PANELS]


class Expanded(library.Readout):
    actors = live.approach.Learned.actors

    def __init__(self,files,limits):
        files.update((Path(__file__),library.ROOT/'results.json'))
        # The live runner temporarily redirects the first practice module to the new study.
        (a,x),(b,y) = PRACTICE
        with patch.object(a,"ROOT",x),patch.object(b,"ROOT",y):
            super().__init__(files,limits)
        deck = library.job.worker._read(live.panel.ALLOCATION)['deck']
        assert self.train.isdisjoint(map(int,deck['fingerprints']))
        selected = self.models[2]
        self.keys,self.durations,self.effects = selected.keys,selected.durations,selected.effects
        del self.models
        assert len(self.keys)==210


def run(slot):
    with patch.object(live,'ROOT',ROOT),patch.object(live.approach,'Learned',Expanded),live.context():
        (live.game.run if slot<4 else live.replay.run)(slot%4)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
