"""CL340. Revise the surface label inside a continuous game."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
from . import separate_surprises as method,outbound_recovery as source
from .outbound_recovery import game,replay,digest,_read,_write

ROOT = Path('artifacts/cl340_active_attribution')


class Memory(game.policy.Stream):
    def __init__(self,player):
        super().__init__('empirical')
        self.player = player

    def write(self,f,design,label,legal):
        super().write(f,design,label-method.transient(self.player.track),legal)


class Rally(source.Rally):
    def __init__(self,arm,online):
        super().__init__(arm,online)
        assert online
        self.player.memory = Memory(self.player)


@contextmanager
def context(slot):
    def save(path,d):
        for mod in (Path(__file__),Path(method.__file__),Path(method.flight.__file__)):
            d['pins'][str(mod.resolve().relative_to(Path.cwd()))] = digest(mod)
        _write(path,d)
    with patch.multiple(source,ROOT=ROOT,Rally=Rally,_write=save),source.context(slot):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with context(slot):
        game.run(slot)
