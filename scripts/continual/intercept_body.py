"""CL1065. Direct acquired stroke under a changing, unobserved joint response."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import sample_games as prepared,intercept_games as motor,fresh_groups as deck
from .sample_games import live,game

ROOT = Path('artifacts/cl1065_intercept_body')
ROLES = ('fixed','reset','carry','rolling')


@contextmanager
def context():
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(motor.__file__),Path(motor.train.__file__),
             Path(motor.motor.__file__),Path(motor.motor.ramp.__code__.co_filename),Path(deck.__file__),
             Path(motor.train.motion_attention.__file__)}
    bank,excluded,_ = motor.train.training(files)
    roster = motor.train.load(deck.ALLOCATION,files)['deck']
    assert excluded.isdisjoint(map(int,roster['fingerprints']))
    lessons = live.lessons
    def preload(sources):
        sources.update(files)
        return lessons(sources)
    class Learning(live.Learning):
        def __init__(self,role,train,history):
            super().__init__('fixed' if role=='rolling' else role,train,history)
            if role!='rolling':
                self.skill = motor.Rally('carry',train,bank)
    with (patch.multiple(live,ROLES=ROLES,lessons=preload,Learning=Learning),
          patch.object(prepared,'ROOT',ROOT),patch.object(game.baseline,'ALLOCATION',deck.ALLOCATION),
          prepared.context()):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.game.run if slot<4 else game.replay.run)(slot%4)
