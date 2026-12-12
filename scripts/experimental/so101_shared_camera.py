"""Use the same calibrated moving camera for two explicit return goals."""
from pathlib import Path

import numpy as np

from . import so101_online, tt1050_wrist as eye, tt1061_wrist_bounce as optical
from . import tt1052_wrist_live as observations, tt1114_usable_face as face
from .tt4_transfer_trial import _hash, _read, _write


class CameraPlayer:
    """Feed only synchronized RGB, encoders, references and table score events.

    The nominal wrist camera model uses surveyed links, aperture and intrinsics
    plus the rough orientation in TT1059. The fixed left lens is optional.
    The stored registration belongs to the 134-degree TT1057 assembly.
    """

    def __init__(self, nominal, bounce_limits, center, rise, *, left=None, checkpoint=None):
        if isinstance(checkpoint, (str, Path)):
            checkpoint = _read(Path(checkpoint))
        self.nominal = nominal
        self.left = left
        self.mode = None
        self.calibration = eye.Registration(_read(face.J.FIT))
        self.table = so101_online.OnlinePlayer(
            so101_online.DEFAULT if checkpoint is None else checkpoint['table'])
        self.bounce = face.Face(bounce_limits, center, rise)
        if checkpoint is not None:
            if checkpoint['prior'] != self.prior():
                raise ValueError('Different camera or motor priors')
            state = checkpoint['bounce']
            if len(state['bias']) != 2 or not np.isfinite(
                    [state['e'], state['g'], *state['bias']]).all() or state['g'] <= 0:
                raise ValueError('Invalid bounce state')
            face.J.D.restore(self.bounce, state)

    @staticmethod
    def prior():
        body = face.J.D.M.T
        return [_hash(f) for f in (face.J.FIT, body.A.MODEL, body.C.MODEL)]

    def checkpoint(self):
        """Save long-term state at a point boundary. Omit transient flight data."""
        return dict(prior=self.prior(), table=self.table.checkpoint(), bounce=self.bounce.state())

    def save(self, path):
        _write(Path(path), self.checkpoint())

    def begin(self, mode):
        if mode not in ('table', 'bounce'):
            raise ValueError('Unknown return goal')
        self.table.checkpoint()
        if mode == 'table':
            self.table.begin_point()
            if self.left is None:
                self.tracker = observations.WristOnly(self.nominal, self.calibration)
            else:
                self.tracker = eye.WristVision(self.left, self.nominal, observations.course.OPTIC,
                                               memory=self.calibration, learn=False)
        else:
            self.bounce.reset()
            self.previous = None
        self.mode = mode
        self.tick = 0

    def step(self, frames, q, reference):
        """60 Hz commands. For table play supply None on odd ticks, starting at zero."""
        if self.mode is None:
            raise RuntimeError('Call begin with a task first')
        expected = {'wrist'} if self.left is None else {'wrist', 'left'}
        if self.mode == 'table' and self.tick % 2:
            if frames is not None:
                raise ValueError('Expected propagation tick without an exposure')
        elif frames is None or set(frames) != expected:
            raise ValueError('Missing or unexpected RGB channel')
        q, reference = np.asarray(q, float), np.asarray(reference, float)
        if self.mode == 'table':
            if frames is not None and self.left is None:
                frames = frames['wrist']
            x = self.tracker.step(self.tick, frames, q)
            command = self.table.step(x, q, reference)
        else:
            wrist = self.calibration.at(self.nominal.at(q))
            b = optical._sight(frames['wrist'])
            if self.left is None:
                p = optical.monocular(wrist, b)
            else:
                p = optical.hybrid(self.left, wrist, optical._sight(frames['left']), b)
            x = None
            if self.previous is not None and p is not None:
                x = np.r_[p, (p - self.previous) / face.J.W.DT]
            self.previous = p
            command = self.bounce.step(x, q, reference)
        self.tick += 1
        return command

    def on_return(self, side):
        if self.mode != 'table':
            raise RuntimeError('Table award outside table play')
        return self.table.on_return(side)

    def on_arm_failure(self):
        if self.mode != 'table':
            raise RuntimeError('Table fault outside table play')
        return self.table.on_arm_failure()
