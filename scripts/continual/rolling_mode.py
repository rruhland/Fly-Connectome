"""CL523. One demonstrated joint variation at the first public reversal."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import rebound_authority as library, fresh_revision as fresh
from .fresh_revision import job,base,game,replay,digest,_read,_write

ROOT = Path('artifacts/cl523_rolling_mode')
RESERVE = ROOT.parent/'tt2423_cl523_roster'
ALLOCATION = RESERVE/'allocation.json'
ROLES = ('rolling','toward','away','unit')


class Player(job.Player):
    def __init__(self,role,train):
        super().__init__('unit' if role=='unit' else 'online',train)
        self.index = 15 if role=='away' else 14

    def command(self,x,q,ref):
        u = super().command(x,q,ref)
        j = len(self.track)-1
        if j>=len(self.commands) or 'rebound' in self.entry:
            return u
        sensed = library.reversal(self.track)
        if sensed is None:
            return u
        tick,f = sensed
        assert j==tick
        d = library.variants((self.keys,self.values),self.key,self.commands,f)
        self.commands = library.apply(self.commands,d[self.index:self.index+1],j,self.clock)[0]
        self.entry['rebound'] = dict(tick=tick,forecast=f.tolist())
        return self.commands[j]


def build(role,train):
    if role=='rolling':
        return job.Rally('online',train)
    obj = job.Rally.__new__(job.Rally)
    obj.player = Player(role,train)
    return obj


@contextmanager
def context():
    write = base._write
    def save(path,d):
        for f in (Path(__file__),Path(library.__file__),Path(library.motor.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,d)
    with patch.multiple(fresh,ROOT=ROOT,ROLES=ROLES,ALLOCATION=ALLOCATION,build=build),patch.object(
            base,'_write',save),fresh.context():
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    if sys.argv[1]=='allocate':
        with patch.multiple(fresh,ROOT=ROOT,RESERVE=RESERVE,ALLOCATION=ALLOCATION,SEED=31852300):
            fresh.allocate()
    else:
        slot = int(sys.argv[1])
        with context():
            (game.run if slot<4 else replay.run)(slot%4)
