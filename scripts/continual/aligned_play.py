"""CL1584. Play one alternative on the first ordinary reply in each complete game."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import inward_play as late, stroke_replication as early, packet_gate_games as prior
from .packet_gate_games import fresh,digest

base = late.base
ROOT = Path('artifacts/cl1584_aligned_play')
LOCK = ROOT.parent/'cl1588_reply_judge/PROTOCOL.md'
N = 12
PANELS = {914:(early.DECK,early.ROOT/'carry/live-0.json.gz'),
          1102:(late.DECK,late.ROOT/'original/live-0.json.gz')}


def history(games):
    gain = fresh.job.revise.Gain()
    n = 0
    starts = []
    for g in games:
        starts.append((deepcopy(gain),n))
        for r in g['requests']:
            v = r['revision']
            assert gain.read()==v['gain'] and n==r['history']
            if 'later' in v:
                gain.update(v['weight']*np.asarray(v['delta']),np.subtract(v['later'],r['choice']['f']))
                n += 1
    return starts


class Player(base.Player):
    def cue(self,h,sign):
        self.select = self.count>0 and not self.used and self.inward>4
        super().cue(h,sign)
        self.entry['aligned'] = self.select
        self.used |= self.select
        self.count += 1

    def direct(self,key):
        if self.select:
            return base.motor.read(self.acquired,key[:6],self.origin,self.bank.limits,'aligned')
        return super().direct(key)


class Rally(base.Rally):
    def __init__(self,earlier,bank,starts):
        self.player = Player('carry',earlier,bank)
        self.starts = iter(deepcopy(starts))

    def begin(self,sign):
        super().begin(sign)
        self.player.gain,self.player.memory.n = next(self.starts)
        self.player.used = False

    def point(self):
        super().point()
        self.player.count = 0


@contextmanager
def context(panel):
    deck,tape = PANELS[panel]
    files = {Path(__file__),ROOT/'PROTOCOL.md',LOCK,tape,ROOT.parent/'cl1580_aligned_pair/results.json'}
    files.update(Path(m.__file__) for m in (late,early,base,prior,fresh))
    starts = history(fresh._read(tape)['games'][:N])
    get = base.game.deck_for
    def subset(d):
        return dict(d,assessment=d['assessment'][:N])
    def check(arm,data,deck,ready):
        with patch.object(prior.assignment,'N',N):
            prior.check(arm,data,subset(deck),ready)
    def build(role,earlier,bank):
        assert role==str(panel)
        return Rally(earlier,bank,starts)
    write = base.base._write
    def save(path,d):
        assert not path.exists()
        d['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
        write(path,d)
    with (patch.multiple(base,ROOT=ROOT,DECK=deck,ROLES=(str(panel),),Rally=build),
          patch.object(base.base,'_write',save),base.context(),
          patch.object(base.game,'deck_for',lambda f:subset(get(f))),
          patch.object(base.replay,'check',check)):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    start = process_time()
    panel,slot = map(int,sys.argv[1:])
    assert slot in (0,4)
    with context(panel):
        (base.game.run if slot==0 else base.replay.run)(0)
    (ROOT/f'cpu-{panel}-{slot}.txt').write_text(str(process_time()-start)+'\n')
