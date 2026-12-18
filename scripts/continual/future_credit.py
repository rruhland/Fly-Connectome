"""CL459. Paired native outcomes under an intervened first motor query."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import experience_attention as original

ROOT = Path('artifacts/cl459_future_credit')
ROLES = ('opposite','neutral')


class Opening(original.Player):
    def cue(self,h,sign):
        if self.first:
            self.first = False
            sign = -sign if self.mode=='opposite' else 0
        super().cue(h,sign)


class Rally(original.Rally):
    def __init__(self,role,train):
        self.player = Opening('fixed',train)
        self.player.mode = role

    def begin(self,sign):
        self.player.first = True
        super().begin(sign)


@contextmanager
def context():
    write = original._write
    def save(path,data):
        data['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = original.digest(__file__)
        write(path,data)
    with patch.multiple(original,ROOT=ROOT,ROLES=ROLES,Rally=Rally,_write=save),original.context():
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with context():
        (original.game.run if slot<2 else original.replay.run)(slot%2)
