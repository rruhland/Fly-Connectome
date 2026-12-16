"""CL362. Replace only the surface update in two full-game players."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import credit_direction as study,live_warning_replay as replay,long_attribution as scalar
from .live_warning import game,center,_read,_write,digest

ROOT = Path('artifacts/cl362_live_credit')
ROLES = ('center','robust_center','carry','robust_carry')


class Stream(study.separation.policy.Stream):
    def __init__(self,player):
        super().__init__('empirical')
        self.player = player
        self.learner = study.Direction()
        self.memory = self.learner.memory

    def write(self,f,design,label,legal):
        self.learner.write(design,label-f,study.separation.transient(self.player.track))


def player(arm,role):
    assert role in ROLES
    if role.endswith('carry'):
        agent = study.live.Rally(arm,'carry')
    else:
        agent = center.Rally(arm,True)
    p = agent.player
    p.memory = scalar.Robust() if role.startswith('robust') else Stream(p)
    return agent


@contextmanager
def context():
    def save(path,d):
        for x in (Path(__file__),Path(game.__file__),Path(study.__file__),Path(study.live.__file__),
                  Path(study.live.warning.__file__),Path(scalar.__file__),Path(study.memory.__file__),
                  Path(study.surface.__file__),Path(study.separation.__file__),Path(study.separation.flight.__file__)):
            d['pins'][str(x.resolve().relative_to(Path.cwd()))] = digest(x)
        _write(path,d)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=player,_write=save),
          patch.multiple(replay.witness,ROOT=ROOT,ROLES=ROLES)):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with context():
        (game.run if slot<4 else replay.witness.run)(slot%4)
