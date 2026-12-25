"""CL1099. One earlier movement, with no donor search or additional probe."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import intercept_body as old
from .intercept_body import live,game,motor
from .body_games import worker,source,ORDER,PITCH

ROOT = Path('artifacts/cl1099_single_donor')
ALLOCATION = old.deck.ALLOCATION
ROLES = ('same','opposite','current','locked')


def evidence(files):
    out = []
    for slot in range(4):
        p = source.ROOT/f'case-{slot}.json.gz'
        files.add(p)
        e = worker._read(p)['evidence']
        assert e['commands'][0]==e['commands'][2]
        out.append(tuple(np.array(e['profiles'][name])[:,PITCH] for name in ('bounce','other_bounce')))
    return out


class Response(live.Reader):
    def __init__(self,limits,frozen):
        super().__init__(limits,[])
        self.frozen = frozen

    def receive(self,lesson):
        if lesson is not None:
            assert lesson.shape==self.priors[0].shape
            self.priors = .9*lesson[None]+.1*self.priors

    def act(self,q,desired,u):
        if self.frozen:
            self.last = None
        return super().act(q,desired,u)


@contextmanager
def context():
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(motor.__file__),Path(motor.train.__file__),
             Path(motor.motor.__file__),Path(motor.motor.ramp.__code__.co_filename),Path(old.deck.__file__),
             Path(motor.train.motion_attention.__file__),Path(live.__file__),Path(live.base.__file__)}
    bank,excluded,_ = motor.train.training(files)
    roster = motor.train.load(ALLOCATION,files)['deck']
    assert excluded.isdisjoint(map(int,roster['fingerprints']))
    donors = evidence(files)
    def preload(sources):
        sources.update(files)
        return []

    class Learning(live.Learning):
        def __init__(self,role,train,history):
            super().__init__(role,train,history)
            self.skill = motor.Rally('carry',train,bank)
            self.reader = Response(self.limits,role=='locked')

    class Paired(live.Harness):
        def begin(self,sign):
            super().begin(sign)
            role = self.policy.role
            lesson = None if role=='current' else donors[ORDER[self.i]][int(role=='opposite')]
            self.policy.reader.receive(lesson)

    with (patch.multiple(live,ROOT=ROOT,ROLES=ROLES,lessons=preload,Learning=Learning,Harness=Paired),
          patch.object(game.baseline,'ALLOCATION',ALLOCATION),live.context()):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.game.run if slot<4 else game.replay.run)(slot%4)
