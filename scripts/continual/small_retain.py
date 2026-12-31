"""CL2005. Keep body and observed rebound updates separable and inspectable."""
from dataclasses import dataclass
import numpy as np

from . import speed_curve_memory as curve
from . import rebound_error as lag
from . import small_excursion_predict as pulse

METHODS = ("blend", "center")
SOURCES = ("material", "both", "latest", "frozen", "wrong", "blind", "prior", "stationary")
ZERO = np.asarray([.65, 0., 0., 0.])


def timing(trajectory):
    """Map a forecast, in counts, onto the earlier predictor's timing scale."""
    prediction = np.asarray(trajectory, dtype=float)
    if prediction.shape!=(72,) or not np.isfinite(prediction).all():
        raise ValueError("Invalid movement prediction")
    q = prediction.reshape(2, 12, 3)
    sweep = np.cumsum([4, 8, 8, 8, 4, 0, -4, -8, -8, -8, -4, 0])
    u = np.broadcast_to(sweep[None, :, None]*np.array([-1, 1])[:, None, None], q.shape)
    response = lag.response(*(np.pad(z, ((0, 0), (1, 0), (0, 0))) for z in (u, q)))
    return curve.lag(response.mean(axis=0)@np.array([2., 1., -1., -.5]))


@dataclass(frozen=True)
class Calibration:
    weights: np.ndarray
    timing: float

    @classmethod
    def observe(cls, policy, encoder, issued):
        record = pulse.evidence(encoder, issued, policy.signature)
        if len(record)!=1:
            raise ValueError("Expected one completed calibration")
        if not record.any():
            return cls(policy.default.copy(), 0.)
        forecast = policy.response.response(record)[0]
        return cls(policy.conditioned(forecast)[0], timing(forecast))


class Memory:
    """One supervised simulated history, no exposure to physical scoring."""
    def __init__(self, motor, source, method, calibration=None):
        if source not in SOURCES or method not in METHODS:
            raise ValueError("Unknown learning rule")
        if source in ("blind", "prior", "stationary"):
            if calibration is not None:
                raise ValueError("This control cannot use calibration")
        elif calibration is None:
            raise ValueError("Missing calibration")
        self.source = source
        self.method = method
        self.calibration = calibration
        self.motor = motor
        if source=="latest":
            self.motor.mode = "last"

    def read(self):
        if not self.calibration:
            return self.motor.weights(), self.motor.estimate().values()
        origin = self.calibration.weights
        state = self.motor.estimate().values()
        if not self.motor.count:
            return origin.copy(), ZERO.copy()
        # Match optical evidence weight even when a timing update is available.
        state[3] = 1.-np.exp(-2.2*self.motor.information[0, 0])
        if self.source not in ("both", "latest"):
            state[2] = self.calibration.timing
        change = curve.features(state)[0]
        if self.method=="blend":
            correction = state[3]*(self.motor.prior-origin)
        else:
            neutral = np.array([.65, 0., state[2], state[3]])
            correction = -curve.features(neutral)[0]@self.motor.gains
        return origin+correction+change@self.motor.gains, state

    def complete(self, reading):
        if self.source not in ("frozen", "stationary") and reading is not None:
            self.motor.update(reading)
