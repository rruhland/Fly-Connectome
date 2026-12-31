"""Public optical observations only. Neither trigger authorizes a physical action."""
from . import reversal111

MODES = ("descent", "upturn")


class Indications:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("unknown public cue")
        self.require_descent = mode=="descent"
        self.track = reversal111.Detector(True)
        self.down = self.side = self.turn = None

    def see(self, obs, cue, fresh):
        self.track.push(obs.frames, obs.blade, obs.time)
        if not fresh or cue is None:
            return None
        t,h,v,d = cue.stamp,cue.height,cue.speed,cue.dt
        side = (.010<=d<=.09 and .030<h<.304 and -.085<cue.lateral<.085 and
                -3.8<v<-.28 and v*d<-.007)
        wrist = self.track.recent
        pair = side and wrist is not None and -.060<=wrist-t<=.064
        reversal = self.track.read(cue)
        if side and self.side is None:
            self.side = obs.time
        if pair and self.down is None:
            self.down = obs.time
        if reversal and self.turn is None:
            self.turn = obs.time
        if self.require_descent and pair:
            return "descent"
        if reversal:
            return "upturn"
        return None


class Inhibit:
    """The evaluator supplies only the external gate state at this observation.

    A blocked cue expires on the spot. Neither the optical signal nor the motor
    receives an external clock or a stored command to play after permission.
    """
    def __init__(self, mode):
        self.evidence = Indications(mode)
        self.first = None

    def observe(self, obs, cue, fresh, permitted):
        if type(permitted) is not bool:
            raise ValueError("explicit simulated interlock state required")
        if self.first is not None:
            return False
        event = self.evidence.see(obs,cue,fresh)
        if permitted and event is not None:
            self.first = [obs.time, event, cue.stamp, cue.height, cue.speed, cue.dt]
            return True
        return False
