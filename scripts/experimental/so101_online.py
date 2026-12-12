"""TT888 online policy. The caller supplies optical estimates, encoders and public scores.

Run in the repository root so the existing fitted motion banks can be loaded.
The checkpoint contains only mutable learning state and the learned adjustment rule.
Each instance owns its in-flight movement, learner and observation history.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import tt553_preference_fit as recovery
from . import tt613_online_forecast as phase
from . import tt888_direct_credit as direct
from .tt4_transfer_trial import _read, _write

DEFAULT = Path('artifacts/tt937_public_player/before_confirmation.json')


class OnlinePlayer:
    """Direct 60 Hz control of five joints, with gripper held.

    Use one instance across games. Call begin_point before each serve, step for
    each control interval, and on_return after a legal bounce by either player.
    Call on_arm_failure only for a failed return by this arm. A partner miss
    gives no feedback. Save and restore between points.
    """

    def __init__(self, checkpoint=DEFAULT, *, frozen=False):
        data = _read(Path(checkpoint)) if isinstance(checkpoint,(str,Path)) else checkpoint
        self.motor = direct.Motor(data['rule'])
        self.frozen = frozen
        self._restore(data)
        self.begin_point()

    def _restore(self, data):
        if list(data['rule'])!=list(self.motor.rule):
            raise ValueError('Motion adjustment rule changed')
        self.memory = direct.E.Memory('locked' if self.frozen else 'carry',deepcopy(data['state']))

    def checkpoint(self):
        if self.waiting or self.move is not None:
            raise RuntimeError('Cannot checkpoint a pending stroke')
        return dict(rule=list(self.motor.rule),state=deepcopy(self.memory.state()))

    def save(self, path):
        _write(Path(path),self.checkpoint())

    def restore(self, checkpoint):
        """Restore the same motor with previously saved memory between points."""
        if self.waiting or self.move is not None:
            raise RuntimeError('Cannot restore over a pending stroke')
        data = _read(Path(checkpoint)) if isinstance(checkpoint,(str,Path)) else checkpoint
        self._restore(data)
        self.begin_point()

    def begin_point(self):
        if getattr(self,'waiting',False):
            raise RuntimeError('An incoming shot still needs its public outcome')
        self.base = recovery.Player('learned')
        self.phase = phase.A.phase_player()
        self.prev = self.move = None
        self.waiting = self.departed = False
        self.age = 0

    def step(self, optical, q, reference):
        """Return a normalized 6-vector from [x,y,z,vx,vy,vz] or None and joint readings."""
        x = None if optical is None else np.asarray(optical,dtype=float)
        q = np.asarray(q,dtype=float)
        ref = np.asarray(reference,dtype=float)
        if q.shape!=(6,) or ref.shape!=(6,) or (x is not None and x.shape!=(6,)):
            raise ValueError('Expected six components per reading')
        limits = self.motor.limits
        u = self.base.command(x,q,ref,*limits)
        self.phase.command(x,q,ref,*limits)
        if self.move is None and x is not None and x[4]<-.85 and self.phase.prior.age==0:
            self.move = direct.E.M.Select(self.motor,self.memory)
            self.age = 0
            self.departed = False
        if self.move is not None:
            if x is not None and x[4]>.85:
                self.departed = True
            if not self.departed:
                u = self.move.step(self.age,x,q,self.prev,ref,limits)
                self.age += 1
        self.prev = q.copy()
        return u

    def _award(self, legal):
        choice = self.move.choice if self.move is not None else None
        self.memory.update(choice,legal)
        self.move = None
        self.waiting = False
        return choice

    def on_return(self, side):
        """Public scoreboard event. -1 for opponent, +1 for this arm."""
        if side==-1:
            if self.waiting:
                raise RuntimeError('Duplicate opponent return')
            self.waiting = True
        elif side==1:
            if self.waiting:
                return self._award(True)
        else:
            raise ValueError('Expected side -1 or 1')

    def on_arm_failure(self):
        if not self.waiting:
            raise RuntimeError('No incoming shot to score')
        return self._award(False)
