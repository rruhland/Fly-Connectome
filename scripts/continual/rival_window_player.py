"""CL2015. Fixed short-approach rule on a pressure player or its lift subclass."""
from . import rival_window_live as live


def change(controller, f, strike):
    """After the inherited cue and before issuing the first rate, adapt the drive."""
    a = controller.move
    if not live.pressure.candidate(controller.branch, a.trigger) or not live.active(f):
        return False
    if controller.mode not in ("learned", "stock"):
        raise ValueError("unexpected pressure policy")
    readout, pressure = controller.models, controller.practice
    z = live.pressure.origin(readout.wide, f, a.ref, readout.normal, a.original, a.bridge)
    weight = pressure.weight(f) if controller.mode=="learned" else 0.
    code = live.pressure.model.motor.transform(f, z, pressure.direction*weight)
    # Retain the old drive outside the clock range defined by the new pulse.
    tick = code[10]
    if f[2]<.40:
        tick += strike.offset[10]*live.pressure.model.motor.SCALE[10]
    if not 9.<tick<41.:
        return False
    a.drive = strike.issue(a.drive, code, f, a.ref, controller.limits,
                            live.actor.Memory().weight(f))
    controller.current["medial"] = "offset" if f[2]<.40 else "brief"
    return True


def extend(base):
    """The base controller retains its command-stage protection and optical updates."""
    class Controller(base):
        def __init__(self, ordinary, models, *args, **kwargs):
            acquired, self.strike = models
            super().__init__(ordinary, acquired, *args, **kwargs)

        def cue(self, t, ref, f):
            super().cue(t, ref, f)
            change(self, f, self.strike)
    return Controller


Controller = extend(live.pressure.Controller)
