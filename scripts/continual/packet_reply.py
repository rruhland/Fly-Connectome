"""CL1574. Branch four known CL1102 opportunities in full games."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import inward_play as original, packet_gate_games as prior
from .packet_gate_games import gate,fresh,digest

base = original.base
ROOT = Path('artifacts/cl1574_packet_reply')
STREAMS = (1,12,13,16)
IDS = (6285,5794,5031,4800)
TAPE = original.ROOT/'original/live-0.json.gz'
PROOF = TAPE.with_name('replay-0.json')


def history(games):
    gain = fresh.job.revise.Gain()
    n = 0
    start = []
    for i,g in enumerate(games):
        if i in STREAMS:
            start.append((deepcopy(gain),n))
        for r in g['requests']:
            v = r['revision']
            assert gain.read()==v['gain'] and n==r['history']
            if 'later' in v:
                gain.update(v['weight']*np.array(v['delta']),np.subtract(v['later'],r['choice']['f']))
                n += 1
    assert tuple(games[i]['points'][0]['card']['id'] for i in STREAMS)==IDS
    return start


class Player(base.Player):
    def command(self,x,q,ref):
        j = len(self.track)
        eligible = j==gate.cal.K and self.entry['length']<=4
        if eligible:
            initial = self.commands
        cmd = super().command(x,q,ref)
        if not eligible:
            return cmd
        sample = gate.cal.replacement(x)
        if sample is None:
            return cmd
        old = self.f+self.entry['gain']*self.evidence
        d = gate.distance(old,self.model.fit.predict(sample))
        radius = self.model.radius()
        self.entry['check'] = dict(distance=d,radius=radius,selected=d>radius)
        if d<=radius:
            return cmd
        self.commands = gate.cal.reconcile(initial,self.direct(sample[0]))
        self.entry['changed'] = not np.array_equal(self.commands,initial)
        return self.commands[j]


class Rally(base.Rally):
    def __init__(self,earlier,bank,model,starts):
        self.player = Player('carry',earlier,bank)
        self.player.model = model
        self.starts = iter(zip(STREAMS,deepcopy(starts),strict=True))

    def begin(self,sign):
        stream,(gain,n) = next(self.starts)
        super().begin((-1,1)[stream%2])
        self.player.gain = gain
        self.player.memory.n = n


@contextmanager
def context():
    from scripts.experimental import tt462_streak_match as feed,tt462_streak_witness as draw
    files = {Path(__file__),TAPE,PROOF,prior.PRACTICE,gate.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (original,base,prior,prior.source,gate,gate.cal,feed,draw))
    starts = history(fresh._read(TAPE)['games'])
    model = prior.practice()
    full = fresh._read(original.DECK)['deck']
    get,serve,required = base.game.deck_for,feed.serve,draw.required_serve
    def subset(deck):
        return dict(deck,assessment=[deck['assessment'][i] for i in STREAMS])
    def check(arm,data,deck,ready):
        with patch.object(prior.assignment,'N',4):
            prior.check(arm,data,subset(deck),ready)
    def build(role,earlier,bank):
        assert role=='practice'
        return Rally(earlier,bank,model,starts)
    write = base.base._write
    def save(path,d):
        assert not path.exists()
        d['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
        write(path,d)
    with (patch.multiple(base,ROOT=ROOT,DECK=original.DECK,ROLES=('practice',),Rally=build),
          patch.object(base.base,'_write',save),base.context(),
          patch.object(base.game,'deck_for',lambda f:subset(get(f))),
          patch.object(feed,'serve',lambda d,i,k:serve(full,STREAMS[i],k)),
          patch.object(draw,'required_serve',lambda d,i,k:required(full,STREAMS[i],k)),
          patch.object(base.replay,'check',check)):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    start = process_time()
    slot = int(sys.argv[1])
    assert slot in (0,4)
    with context():
        (base.game.run if slot==0 else base.replay.run)(0)
    (ROOT/f'cpu-{slot}.txt').write_text(str(process_time()-start)+'\n')
