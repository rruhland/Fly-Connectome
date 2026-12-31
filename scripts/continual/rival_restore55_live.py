"""CL2055. Apply the same movement feedback to an ordinary command stream.

No camera, game state, recorded targets, snapshots or simulator dependencies.
"""
import numpy as np

from . import rival_restore55 as body

ROLES = ("stock", "catch", "simple", "blind", "unchanged", "rates", "pursue", "carry", "reset")


class Predictor:
    """A home-relative encoder goal inferred from the current requested motion."""
    def __init__(self, readout, limits, home):
        self.step, self.lo, self.hi = np.asarray(limits)[:, :5]
        self.readout = readout
        self.q = self.ref = np.array(home[:5])
        self.v = np.zeros(5)

    def advance(self, u):
        prev = self.ref
        self.ref = np.clip(prev+self.step*u, self.lo, self.hi)
        row = np.concatenate(((prev-self.q)/self.step, self.v, (self.ref-prev)/self.step))
        self.v = self.readout.weights@row
        self.q = self.q+self.step*self.v


class Restore:
    """Input a public target rate at the original home and the current arm read."""
    def __init__(self, role, models, limits, home, last_q):
        if role not in ROLES or role == "stock":
            raise ValueError(role)
        self.role = role
        self.last_q = np.array(last_q[:5])
        name = role if role in ("blind", "rates", "catch") else (
            "blind" if role in ("simple", "unchanged") else "frozen")
        model = models["prior" if role == "unchanged" else "paired"]
        self.drive = body.Feedback(model, limits, home[:5], name)
        self.goal = Predictor(models["direct"], limits, home[:5]) if name == "frozen" else None

    def command(self, q, ref, requested):
        drive = self.drive
        if self.role == "simple":
            error = (drive.target-ref)/drive.stride
            issued = np.clip(requested+np.clip(.2*error, -.4, .4), -.8, .8)
            return drive.step(None, ref, requested, applied=issued)
        if self.goal is not None:
            # On the first read, infer the prehistory at rest at the ready posture.
            if drive.previous is None:
                drive.state[:5] = (drive.target-self.last_q)/drive.stride
            issued = drive.step(q, ref, requested, desired=self.goal.q)
            self.goal.advance(requested)
            return issued
        if self.role == "rates" and drive.previous is None:
            drive.state[:5] = (drive.target-q)/drive.stride
            drive.state[5:10] = (self.last_q-q)/drive.stride
        return drive.step(None, ref, requested)
