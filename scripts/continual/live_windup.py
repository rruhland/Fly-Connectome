"""CL110. Use an optical cue to anticipate the direct motor's windup."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import windup as early,windup_deck as deck,live_impulse as live
from .windup_deck import ROOT,PLAN,_read,_write,digest

ROLES = ('ordinary','immediate')
BUILD = live.protocol


def folder(slot,role):
    return ROOT/f'case-{slot}'/role/'direct'


def context():
    return patch.multiple(live,deck=deck,PLAN=PLAN,ROOT=ROOT,ROLES=ROLES)


def protocol(slot,role):
    with context():
        p = BUILD(slot,role)
    files = [Path(o.__file__) for o in (early,early.key,live,deck.previous)]+[Path(__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    p.update(gate='CL110 paired whole games.')
    return p


class Preparation:
    def __init__(self,role,F,bank):
        self.role,self.F,self.bank = role,F,bank
        self.goal = None

    def issue(self,x,ref,limits,amount,u):
        if self.goal is None and early.cue([dict(x=x)]):
            self.goal = early.windup(self.F,x,self.bank,amount,limits)
        if self.goal is None or self.role=='ordinary':
            return u
        return np.r_[np.clip((self.goal-ref[:5])/limits[0,:5],-.8,.8),0.]


def run(slot,role):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task,tt2054_live_policy as F
    L = task.F.L.G.L
    with np.load(F.BANK) as f:
        bank = dict(f)
    grip = None

    class Grip(live.Calibration):
        def __init__(self,*args):
            nonlocal grip
            super().__init__(*args)
            grip = self

    class Player(L.Player):
        def command(self,x,q,ref,stride,lo,hi):
            u = super().command(x,q,ref,stride,lo,hi)
            if not self.windows or not self.windows[-1].get('outgoing'):
                return u
            w = self.windows[-1]
            if 'anticipation' not in w:
                self.prep = Preparation(role,F,bank)
                w['anticipation'] = []
            v = self.prep.issue(x,ref,np.asarray([stride,lo,hi]),grip.amount,u)
            w['anticipation'].append([self.tick-1,None if x is None else x.tolist(),
                                       ref[:5].tolist(),self.prep.goal is not None])
            return v

    with context(),patch.multiple(live,protocol=protocol,Calibration=Grip),patch.object(L,'Player',Player):
        live.run(slot,role)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
