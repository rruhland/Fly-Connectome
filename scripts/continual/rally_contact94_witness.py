"""CL2094. Public reissue with the corrected fixed acquisition, unchanged tests."""
from pathlib import Path
from unittest.mock import patch

from . import rally_contact94_reissue as replay, rally_contact94_sign as sign
from .rally_contact94_sign import ROOT


def signed(files):
    files.add(Path(__file__))
    return sign.build(files)


if __name__=="__main__":
    with patch.object(replay.study,"ready",signed):
        replay.run(sign.PILOT,ROOT/"reissue-corrected.json",measured=True)
        replay.run(sign.TEST,ROOT/"reissue-repeat.json",measured=True)
