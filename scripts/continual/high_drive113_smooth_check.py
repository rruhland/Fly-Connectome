"""CL2113. Verify the changed interpolation against the archived original motion."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np

from . import high_drive113_smooth as smooth, high_drive113_smooth_fit as trained
from . import high_drive113_check as cuts
from .high_drive113_check import ROOT,checked,save

OUT = {"practice":ROOT/"smooth-checks.json.gz","validation":ROOT/"smooth-transfer.json.gz"}


def run(stage):
    if stage=="practice":
        files = {Path(__file__),Path(smooth.__file__),Path(trained.__file__)}
        selection = checked(trained.OUT,files)
        if not smooth.MODEL.exists():
            i = selection["selected"]
            save(smooth.MODEL,files,weights=selection["evidence"][i]["weights"])
        else:
            np.testing.assert_array_equal(smooth.load(files),
                    selection["evidence"][selection["selected"]]["weights"])
    def load(files):
        files.update({Path(__file__),Path(trained.__file__)})
        checked(trained.OUT,files)
        return smooth.load(files)
    actor = SimpleNamespace(MODEL=smooth.MODEL,load=load,respond=smooth.respond)
    with patch.multiple(cuts,OUT=OUT,skill=actor):
        cuts.run(stage)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1])
