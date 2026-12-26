"""CL1558. The frozen local center edit in complete assisted development play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import crossing_games_deck as assignment, fresh_revision as fresh
from .crossing_games_deck import ROOT, DECK, edit, digest
from .crossing_edit_native import baseline, split, local_drive, archive

ROLES = ('unchanged','toward')


class Player(fresh.job.Player):
    def __init__(self,train,settings):
        super().__init__('online',train)
        self.settings = settings

    def cue(self,h,sign):
        super().cue(h,sign)
        self.at = edit.model.start(self.f)
        self.previous = None
        self.actor = None

    def command(self,x,q,ref):
        j = len(self.track)
        u = super().command(x,q,ref)
        if j==self.at and j>fresh.job.revise.K and j+16<=len(self.commands):
            self.actor = edit.Actor(self.settings,self.f,self.commands,1.)
            self.actor.previous = self.previous
        self.previous = q[:5].copy()
        if self.actor is None or j>=self.actor.stop:
            return u
        result = self.actor(j,q[:5],ref[:5])
        if j==self.at:
            self.entry['center'] = dict(at=j,cut=self.actor.cut,
                edit=self.actor.edit.tolist(),prediction=self.actor.predicted,changed=[])
        if not np.array_equal(u,result):
            self.entry['center']['changed'].append(j)
        return result


class Rally(fresh.job.Rally):
    def __init__(self,train,settings):
        self.player = Player(train,settings)


def check(arm,data,deck,ready):
    """Use the historical public command witness at an eight-start roster size."""
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==digest(feed.motor.G.FEEDS)
    agent = fresh.game.player(arm,data['role'])
    stride,lo,hi = agent.player.bank.limits[:,:5]
    assert len(data['games'])==len(deck['assessment'])==assignment.N
    for i,g in enumerate(data['games']):
        agent.begin((-1,1)[i%2])
        for k,p in enumerate(g['points']):
            card,shot = feed.required_serve(deck,i,k)
            assert p['card']==card and p['shot']==shot
            agent.point()
            ref = np.asarray(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                assert receipt==(j in paid)
                np.testing.assert_array_equal(ref,r)
                cmd = agent.step(receipt,x,np.array(q),ref)
                assert np.max(abs(cmd))<=.8
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                ref = np.clip(ref+stride*cmd,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.memory.memory.n


@contextmanager
def context():
    practice,_,limits,pose,shift,_,sources = split.reverse_split()
    response,_,_ = local_drive.acquire(practice,limits)
    settings = response,pose,shift,limits
    files = {Path(__file__),DECK,*sources}
    files.update(Path(m.__file__) for m in (assignment,edit,edit.model,edit.model.prior,baseline,
                                             split,local_drive,archive,fresh))
    def build(role,train):
        if role=='unchanged':
            return fresh.job.Rally('online',train)
        assert role=='toward'
        return Rally(train,settings)
    write = fresh.base._write
    def save(path,data):
        assert not path.exists()
        data['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
        write(path,data)
    with (patch.multiple(fresh,ROOT=ROOT,ALLOCATION=DECK,ROLES=ROLES,build=build),
          patch.object(fresh.base,'_write',save),fresh.context(),
          patch.object(fresh.replay,'check',check)):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    start = baseline.cpu()
    slot = int(sys.argv[1])
    assert slot in (0,1,4,5)
    with context():
        (fresh.game.run if slot<4 else fresh.replay.run)(slot%4)
    (ROOT/f'cpu-{slot}.txt').write_text(str(baseline.cpu()-start)+'\n')
