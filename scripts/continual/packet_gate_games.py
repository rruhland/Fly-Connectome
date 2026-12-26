"""CL1571. A frozen optical consistency check beside ongoing rolling revision."""
from contextlib import contextmanager
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import packet_gate_games_deck as assignment, fresh_revision as fresh
from .packet_gate_games_deck import ROOT, DECK, PRACTICE, gate, source, digest

ROLES = ('rolling','practice')


def practice():
    model = gate.Model()
    for *_,sample,label in source.examples(fresh._read(PRACTICE)['games']):
        model.observe(sample,label)
    assert model.fit.n==93
    return model


class Player(fresh.job.Player):
    def __init__(self,train,model):
        super().__init__('online',train)
        self.model = model

    def command(self,x,q,ref):
        j = len(self.track)
        eligible = j==gate.cal.K and self.entry['length']<=4
        if eligible:
            initial = self.commands
        u = super().command(x,q,ref)
        if not eligible:
            return u
        sample = gate.cal.replacement(x)
        if sample is None:
            return u
        old = self.f+self.entry['gain']*self.evidence
        d = gate.distance(old,self.model.fit.predict(sample))
        radius = self.model.radius()
        self.entry['check'] = dict(distance=d,radius=radius,selected=d>radius)
        if d<=radius:
            return u
        key = np.r_[sample[0],self.key[6]]
        raw = fresh.job.revise.motor.recall(self.keys,self.values,key,'small')
        self.commands = gate.cal.reconcile(initial,raw)
        self.entry['changed'] = not np.array_equal(self.commands,initial)
        return self.commands[j]


class Rally(fresh.job.Rally):
    def __init__(self,train,model):
        self.player = Player(train,model)


def check(arm,data,deck,ready):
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
    model = practice()
    files = {Path(__file__),DECK,PRACTICE}
    files.update(Path(m.__file__) for m in (assignment,gate,gate.cal,source,source.archive,fresh))
    def build(role,train):
        if role=='rolling':
            return fresh.job.Rally('online',train)
        assert role=='practice'
        return Rally(train,model)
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
    start = process_time()
    slot = int(sys.argv[1])
    assert slot in (0,1,4,5)
    with context():
        (fresh.game.run if slot<4 else fresh.replay.run)(slot%4)
    (ROOT/f'cpu-{slot}.txt').write_text(str(process_time()-start)+'\n')
