"""CL1982. Offline CL1958 optical adapter, independent of motor and camera code."""
from dataclasses import replace

from .support_arc import Follow


class Vision:
    """Supply completed CL1965 Images once per read. Recreate at a new setup.

    One public Observation enters observe. The ordinary optical estimate
    comes back with only the engagement diagnostic replaced. A missing
    image batch supplies no arc evidence. Never treat a cue as authority.
    """
    def __init__(self, mode="arc"):
        if mode not in ("strict", "arc", "follow", "checked", "cross"):
            raise ValueError("Unknown optical comparison")
        self.mode = mode
        self.inspector = Follow()
        self.images = None

    def observe(self, obs):
        batch, self.images = self.images, None
        return self.read(obs.time, obs.blade, obs.frames, batch)

    def read(self, now, blade, frames, images):
        estimate, flags, _ = self.inspector.read(now, blade, frames, images)
        return replace(estimate, engage=flags[self.mode])
