"""CL1476. Reuse contact coordinates under a changing body response time."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import table_queue as bench
from .table_queue import prior

ROOT = Path('artifacts/cl1476_timed_intercept')
MODES = ('image','informed','restart','carry')
UNIT = 2*np.pi/4096


class Lag:
    """Compare the command history against changes at the encoder."""
    def __init__(self):
        self.errors = np.zeros(5)
        self.count = 0
        self.clear()

    def clear(self):
        # Never difference across a restart or score a missing observation.
        self.u = self.q = None
        self.increments = np.zeros((5,5))

    def observe(self,ref,q):
        ref = np.asarray(ref,dtype=float)
        q = np.rint(np.asarray(q)/UNIT)*UNIT
        if (q.shape!=(5,) or ref.shape!=(5,) or not np.isfinite([q,ref]).all()):
            raise ValueError('Expected five angles')
        if self.q is not None:
            self.increments[1:] = self.increments[:-1].copy()
            self.increments[0] = ref-self.u
            if np.max(abs(self.increments))>=UNIT:
                error = self.increments-(q-self.q)
                self.errors = .75*self.errors+np.sum(error**2,axis=1)
                self.count += 1
        self.u,self.q = ref.copy(),q
        return int(np.argmin(self.errors))


def revise(old,new,j):
    new = new.copy()
    new[j:2*j] += (new[:j]-old[:j]).mean(0)
    new[:j] = old[:j]
    return np.clip(new,-.8,.8)


class Player(prior.Player):
    def __init__(self,mode,earlier,bank):
        super().__init__('carry',earlier,bank)
        self.rule = mode
        self.fit = Lag()

    def observe(self,age,ref,q):
        self.age = age
        self.lag = self.fit.observe(ref,q)

    def delay(self):
        return self.age+dict(image=0,informed=2,restart=self.lag,carry=self.lag)[self.rule]

    def cue(self,h,sign):
        if self.rule=='restart':
            self.fit = Lag()
            self.lag = self.fit.observe(self.latest,h['q'][:5])
        self.lead = self.delay()
        super().cue(h,sign)
        self.entry.update(age=self.age,body=self.lag,deduct=self.lead,writes=self.fit.count)

    def direct(self,key):
        keys,codes,_ = self.acquired
        i,w = prior.motor.address(keys,key[:6])
        return prior.motor.decode(w@codes[i],key[2]*60.-self.lead,self.origin,self.bank.limits)

    def command(self,x,q,ref):
        j = len(self.track)
        if j==prior.revise.K:
            updated = self.delay()
            self.entry.update(body4=self.lag,deduct4=updated,writes4=self.fit.count)
            if updated!=self.lead:
                self.lead = updated
                self.commands = revise(self.commands,self.direct(self.key),j)
        return super().command(x,q,ref)


class Rally(bench.Queued):
    def __init__(self,role,earlier,bank):
        self.player = Player(role,earlier,bank)
        self.channel = bench.Delivery(*bench.DELAYS[role])

    def point(self):
        super().point()
        self.player.fit.clear()

    def on_read(self,t,stamp,accepted,q,applied):
        # Only an image timestamp, our own target and proprioception.
        self.player.latest = self.target.copy()
        self.player.observe(0 if stamp is None else t-stamp,self.target,q)


def run(slot):
    with patch.multiple(bench,ROOT=ROOT,DELAYS=dict.fromkeys(MODES,(2,2))):
        bench.run(slot,Rally,(Path(__file__),))


if __name__=='__main__':
    run(int(sys.argv[1]))
