"""Offline public proposal stream for CL1991. No simulator, clock or device owner."""
from dataclasses import asdict
import numpy as np
from . import field_session as motor, speed_curve as observation, speed_curve_memory as adaptive
from . import rebound_error as older
from .support_arc_feedback import Vision


class Shadow:
    """A proposal is never an acknowledgment. Feed the actual receipt to accept."""
    def __init__(self,weights,observer,change=None,mode="curve"):
        if mode not in ("curve","previous","fixed"):
            raise ValueError("unsupported feedback")
        self.mode=mode
        self.prior=np.asarray(weights,dtype=float).copy()
        if self.prior.shape!=(motor.rates.DIM,) or not np.isfinite(self.prior).all():
            raise ValueError("invalid motor")
        self.observer=observer
        self.reader=None
        if mode=="curve":
            self.reader=adaptive.Memory(self.prior,change)
        if mode=="previous":
            self.reader=older.Memory(self.prior,change)
        self.session=self.pending=None

    def weights(self):
        return self.prior.copy() if self.reader is None else self.reader.weights()

    def save(self):
        if self.session is not None:
            raise RuntimeError("unfinished attempt")
        return dict(mode=self.mode,observer=self.observer,version=1,
                    reader=None if self.reader is None else self.reader.save())

    def restore(self,value):
        if self.session is not None:
            raise RuntimeError("unfinished attempt")
        if (value.get("mode")!=self.mode or value.get("observer")!=self.observer or
                value.get("version")!=1 or (value["reader"] is None)!=(self.reader is None)):
            raise ValueError("incompatible memory")
        if self.reader is not None:
            self.reader.restore(value["reader"])

    def begin(self):
        if self.session is not None:
            raise RuntimeError("unfinished attempt")
        self.trace=observation.Trace()
        self.session=motor.Session(self.weights())
        self.session.vision=Vision(self.observer)
        return self.session.vision

    def predict(self,obs):
        if self.session is None or self.pending is not None:
            raise RuntimeError("expected begin or receipt")
        proposal=self.session.predict(obs)
        self.pending=obs,proposal
        return proposal

    def accept(self,receipt):
        if self.pending is None:
            raise RuntimeError("missing observation")
        self.session.accept(receipt)
        self.trace.observe(*self.pending,receipt)
        self.pending=None

    def finish(self,*,commit=True):
        if self.session is None or self.pending is not None:
            raise RuntimeError("incomplete exchange")
        record=self.trace.finish() if self.mode=="previous" else self.trace.reading()
        if self.reader is not None and commit and self.trace.valid:
            self.reader.update(record)
        self.session=None
        return None if record is None else asdict(record)
