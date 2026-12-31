"""CL1982. Later development correction for support projecting above the ball."""
from dataclasses import replace

from .support_arc_feedback import Vision


def withdrew(side, wrist, initial_side, initial_wrist):
    """Both views should lose nearby foreground relative to the held mark."""
    return (side.near < max(.08, .5*initial_side.near)
            and wrist.near < max(.08, .5*initial_wrist.near))


class Retreat(Vision):
    """Drop-in observation comparison. All limitations of Vision apply."""
    def __init__(self):
        super().__init__("arc")

    def read(self, now, blade, frames, images):
        estimate, flags, info = self.inspector.read(now, blade, frames, images)
        engage = (flags["arc"] and withdrew(info["side"], info["wrist"],
                                           info["initial_side"], info["initial_wrist"]))
        return replace(estimate, engage=engage)
