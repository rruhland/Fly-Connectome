"""CL1102. One learned optical correction, direct joint control on fresh games."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import intercept_games as base,inward_play_deck as deck,flight_context as fit
from .inward_play_deck import ROOT,DECK
from .intercept_games import train,digest,game,replay,live

ROLES = ('original','inward','fixed','cold')
K = fit.K


def practice(games):
    model = fit.Online()
    for g in games:
        for j,pred,keys,label,_ in fit.observe(g):
            if j and label is not None:
                model.write(keys[0],label-pred)
    return model


class Player(base.Player):
    def __init__(self,role,earlier,bank,initial):
        super().__init__('carry',earlier,bank)
        self.policy = role
        self.residual = fit.Online() if role=='cold' else deepcopy(initial)

    def cue(self,h,sign):
        super().cue(h,sign)
        self.count += 1
        self.pre = self.recent[:-1]
        self.record = None

    def command(self,x,q,ref):
        j = len(self.track)
        if self.count<=1:
            return super().command(x,q,ref)
        if j==K:
            initial = self.commands
        cmd = super().command(x,q,ref)
        if j==K:
            seq = self.pre+self.track
            a = fit.key(seq,None,None,len(self.pre),self.f,False)
            raw = self.f.copy()
            if self.entry['length']<=4:
                df = self.gain.read()*self.evidence
                if self.f[2]+df[2]>0:
                    raw += df
            self.record = a,raw
            shift = np.clip(self.residual.read(a),-2.,2.)*fit.SCALE
            self.entry['inward'] = dict(n=self.residual.n,delta=shift.tolist())
            if np.any(shift) and raw[2]+shift[2]>0.:
                u = self.direct(raw+shift)
                u[K:2*K] += (u[:K]-initial[:K]).mean(0)
                u[:K] = initial[:K]
                self.commands = np.clip(u,-.8,.8)
                cmd = self.commands[K]
        if self.entry.get('learned_at')==j and self.policy!='fixed':
            a,raw = self.record
            self.residual.write(a,np.subtract(self.entry['later'],raw))
        return cmd


class Rally(base.Rally):
    def __init__(self,role,earlier,bank,initial):
        self.player = Player(role,earlier,bank,initial)

    def point(self):
        super().point()
        self.player.count = 0
        self.player.recent = []

    def step(self,receipt,x,q,ref):
        p = self.player
        p.recent = p.recent[-8:]+[x]
        return super().step(receipt,x,q,ref)


Earlier = base.Rally


@contextmanager
def context():
    files = {Path(m.__file__) for m in (deck,base,fit,fit.cam,sys.modules[__name__])}
    games = fit.read(909,'carry',files)
    assert {p['card']['id'] for g in games for p in g['points']}.isdisjoint(
        map(int,train.load(DECK,files)['deck']['fingerprints']))
    initial = practice(games)
    def build(role,earlier,bank):
        if role=='original':
            return Earlier('carry',earlier,bank)
        return Rally(role,earlier,bank,initial)
    write = base.base._write
    def save(path,data):
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,data)
    with patch.multiple(base,ROOT=ROOT,DECK=DECK,ROLES=ROLES,Rally=build),patch.object(
            base.base,'_write',save),base.context():
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.run if slot<4 else replay.run)(slot%4)
