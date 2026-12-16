"""CL348. Fixed center readout in continuous native play with and without updates."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import swing_room as motor,outbound_recovery as source
from .outbound_recovery import game,replay,_read,_write,digest

ROOT = Path('artifacts/cl348_center_play')
ROLES = ('online','frozen')


class Player(game.live.Player):
    def __init__(self,arm,online):
        super().__init__(arm)
        if not online:
            self.memory = game.policy.Stream('reset')
        self.shift = motor.job.load_shift()

    def cue(self,h,sign):
        super().cue(h,sign)
        d = motor.change(self.arm,self.shift,self.f+self.d@self.theta,self.aim,self.rate,
                         self.clock,self.bank.limits,sign)[-1]
        self.aim += d[:5]
        self.clock += float(d[5])


class Rally(source.Rally):
    def __init__(self,arm,online):
        self.player = Player(arm,online)


def complete(deck,witness):
    if witness:
        from scripts.experimental import tt462_streak_witness as service
    else:
        from scripts.experimental import tt462_streak_match as service
    pool,raw = service.measured()
    for i in deck['continuation_ids']:
        deck['shots'].setdefault(str(i),pool.rotate(raw[i]))
    return deck


@contextmanager
def context(slot,witness=False):
    from scripts.experimental import tt462_streak_match as match,tt462_streak_witness as judge
    service = judge if witness else match
    def read(path):
        d = _read(path)
        if Path(path)==source.SOURCES[i//2](i%2):
            complete(d['deck'],witness)
        return d
    i = slot%4
    role = ROLES[slot//4]
    folder = ROOT/role
    def build(arm,online):
        return Rally(arm,role=='online')
    def save(path,d):
        d['online'] = role=='online'
        d['role'] = role
        d['feeds_sha256'] = digest(service.motor.G.FEEDS)
        d['pins'].pop(str(folder/'PROTOCOL.md'),None)
        files = (Path(__file__),Path(service.__file__),Path(service.measured()[0].__file__),Path(source.__file__),Path(motor.__file__),Path(motor.job.__file__),
                 Path(motor.forecast.__file__),motor.forecast.optics.gap.DATA,ROOT/'PROTOCOL.md')
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    def hash_file(path):
        return digest(ROOT/'PROTOCOL.md' if Path(path)==folder/'PROTOCOL.md' else path)
    folder.mkdir(exist_ok=True)
    with (patch.multiple(game,ROOT=folder,Rally=build,source=source.SOURCES[i//2],digest=hash_file,_write=save,_read=read),
          patch.multiple(replay,ROOT=folder,_write=save,_read=read)):
        yield


if __name__=='__main__':
    index = int(sys.argv[1])
    with context(index):
        game.run(index%4)
