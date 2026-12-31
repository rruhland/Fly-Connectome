"""CL2113. Attach the learned movement to CL2095 with its optical early(t) method."""
from pathlib import Path

from . import high_drive113_skill as skill


def load(files):
    files.add(Path(__file__))
    return skill.load(files)


def extend(base):
    """Preserve the inherited early(t) forecast after recording the movement flag."""
    class Controller(skill.extend(base)):
        def cue(self,t,ref,f):
            super().cue(t,ref,f)
            self.early_used = self.__dict__.pop("early")

    return Controller
