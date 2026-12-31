"""CL2016. The pressure arm with the frozen low and wide lift."""
from pathlib import Path

from . import rival_cushion as policy

ROLE = "soft"


def library(files):
    files.update({Path(__file__), Path(policy.__file__)})
    return policy.live.library(files)


class Controller(policy.live.Controller):
    def support(self):
        return policy.Lift(self.optical, self.limits, self.previous_q, ROLE)
