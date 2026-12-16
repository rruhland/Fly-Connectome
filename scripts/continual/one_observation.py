"""CL360. Isolate a single optical write for diagnosis, never a deployment rule."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from . import live_warning as origin,live_warning_replay as replay
from .live_warning import game,ROLES,digest,_write

ROOT = Path('artifacts/cl360_one_observation')


class Omit(game.game.policy.Stream):
    def __init__(self):
        super().__init__('empirical')
        self.attempts = 0

    def write(self,f,design,label,legal):
        self.attempts += 1
        if self.attempts!=20:
            super().write(f,design,label,legal)


class Rally(origin.Rally):
    def __init__(self,arm,role):
        super().__init__(arm,role)
        assert role=='carry'
        self.player.memory = Omit()


@contextmanager
def context():
    with origin.context():
        save = game._write
        def write(path,d):
            d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
            save(path,d)
        with patch.multiple(game,ROOT=ROOT,player=Rally,_write=write):
            yield


def run(proof):
    with context(),patch.multiple(replay.witness,ROOT=ROOT,ROLES=ROLES):
        (replay.witness.run if proof else game.run)(2)


if __name__=='__main__':
    import sys
    run(bool(int(sys.argv[1])))
