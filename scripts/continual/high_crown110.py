"""CL2110. One public warning and an acquired joint-rate pulse on high forehands."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import rival_arc72 as arc

MODEL = Path("artifacts/cl2110_high_crown/stroke.json")


def load(files):
    files.update([MODEL, Path(__file__), Path(arc.__file__), Path(arc.prior.__file__)])
    a = np.array(json.loads(MODEL.read_bytes())["rates"], dtype=float)
    if a.shape != (2, 5) or not np.isfinite(a).all() or np.max(abs(a)) > .32:
        raise ValueError("invalid rates")
    return a


@dataclass(frozen=True)
class Signal:
    tick: int
    end: int
    side: float
    kind: int
    strength: float
    radius: float
    height: float
    net: float


def warning(drive, tick, packet):
    """Estimate the endpoint of the unchanged drive from one optical observation."""
    f = arc.prior.second(tick, packet)
    if f is None or not 1.08 < f[1] < 1.55:
        return None
    meet = arc.encounter(drive.body, drive.shift, drive.measured, f, tick)
    if meet is None:
        return None
    t, delta, _, _, net, _ = meet
    height = float(delta[2])
    radius = float(np.linalg.norm(delta))
    side = 1. if f[0] >= 0. else -1.
    if height > .045 and radius > .065:
        kind, amount = 0, (radius-.065)/.012
    elif height < .020 and net < .960:
        kind, amount = 1, (.960-net)/.055
    else:
        kind, amount = -1, 0.
    return Signal(tick, int(t), side, kind, float(np.tanh(amount)), radius, height, float(net))


def pulse(tape, signal, rates):
    """A smooth rate change which vanishes at the existing contact clock."""
    if signal is None or signal.kind < 0:
        return tape
    a, b = signal.tick, signal.end
    if not 0 <= a <= b-4 or b > len(tape):
        raise ValueError("invalid warning time")
    k = (np.arange(b-a)+.5)/(b-a)
    shape = np.sin(np.pi*k)**2
    delta = rates[signal.kind]*[signal.side, 1., 1., 1., signal.side]
    tape = tape.copy()
    tape[a:b] = np.clip(tape[a:b]+signal.strength*shape[:, None]*delta, -.8, .8)
    return tape


class Read:
    """The decision and its input are latched before the first changed command."""
    def __init__(self, rates):
        self.rates = rates
        self.at = self.signal = None

    def observe(self, drive, k, packet):
        if self.at is not None or k >= len(drive.tape) or packet is None:
            return
        if np.shape(packet) != (6,) or not np.isfinite(packet).all():
            return
        if packet[1] <= -1.16 and packet[4] < -.85 and packet[5] > 0.:
            self.at = k
            self.signal = warning(drive, k, packet)
            drive.tape = pulse(drive.tape, self.signal, self.rates)


def extend(base):
    """Apply over CL2095 hold with all inherited learning and recovery intact."""
    class Controller(base):
        def __init__(self, *args, crown, **kwargs):
            super().__init__(*args, **kwargs)
            if self.response != "hold":
                raise ValueError("CL2110 requires the held high movement")
            self.crown = crown

        def point(self):
            super().point()
            self.warning = None

        def cue(self, t, ref, f):
            super().cue(t, ref, f)
            self.warning = Read(self.crown) if self.branch == "high_front" else None

        def command(self, t, u):
            if self.warning is not None:
                self.warning.observe(self.high_drive, t-self.finish, self.packet)
            return super().command(t, u)
    return Controller
