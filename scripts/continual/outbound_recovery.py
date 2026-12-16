"""CL338. Is there value in returning sooner between successive goals?"""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import reach_reserve as old
from .reach_reserve import game,replay,digest,_read,_write

ROOT = Path('artifacts/cl338_outbound_recovery')
SOURCES = game.source,old.source


class Rally(game.Rally):
    def point(self):
        super().point()
        self.initial = None
        self.fired = self.recovering = False

    def step(self,receipt,x,q,ref):
        if self.initial is None:
            self.initial = ref[:5].copy()
        n = len(self.requests)
        cmd = super().step(receipt,x,q,ref)
        if len(self.requests)>n:
            self.recovering = False
            self.fired = True
        elif self.fired and not self.recovering and (receipt or (x is not None and x[4]>.85)):
            self.recovering = True
            self.requests[-1]['recovery'] = self.phase-1
        if self.recovering:
            return np.clip((self.initial-ref[:5])/self.player.bank.limits[0,:5],-.8,.8)
        return cmd


@contextmanager
def context(index):
    group = int(index in (2,3))
    folder = ROOT/('receipt' if index>=4 else 'outbound')
    folder.mkdir(exist_ok=True)
    def build(arm,online):
        return old.Rally(arm,True,'ready') if index>=4 else Rally(arm,True)
    def h(path):
        return digest(ROOT/'PROTOCOL.md' if Path(path)==folder/'PROTOCOL.md' else path)
    def save(path,d):
        d['online'] = True
        d['index'] = index
        d['pins'].pop(str(folder/'PROTOCOL.md'),None)
        for f in (ROOT/'PROTOCOL.md',Path(__file__),Path(old.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.multiple(game,ROOT=folder,source=SOURCES[group],Rally=build,digest=h,_write=save),
          patch.multiple(replay,ROOT=folder,_write=save)):
        yield


if __name__=='__main__':
    index = int(sys.argv[1])
    with context(index):
        game.run(index%4)
