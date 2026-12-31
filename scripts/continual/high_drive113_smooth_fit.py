"""CL2113. Repeat the same acquisition from the earlier direct readout with a smooth arm."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from . import high_drive113_motor as motor, high_drive113_smooth as smooth
from .high_drive113_motor import ROOT, skill, checked, save

OUT = ROOT/"smooth-fit.json.gz"
PREVIOUS = motor.OUT


def run():
    def inputs(path,files):
        if path==motor.prior.OUT:
            files.update({Path(__file__),Path(smooth.__file__),ROOT/"SMOOTH.md"})
            checked(PREVIOUS,files)
            return checked(skill.MODEL,files)
        return checked(path,files)
    adapted = SimpleNamespace(MODEL=smooth.MODEL,motion=smooth,decode=skill.decode)
    with patch.multiple(motor,skill=adapted,checked=inputs,OUT=OUT):
        motor.run()


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
