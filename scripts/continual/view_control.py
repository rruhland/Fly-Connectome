"""CL1007. Admit the same kinds of views but withhold the actual correction."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import camera_carry as source
from .camera_carry import play

ROOT = Path('artifacts/cl1007_view_control')
ROLES = ('shadow',)


class Visual(source.Memory):
    def __init__(self,role):
        assert role=='shadow'
        super().__init__('nearest')

    def update(self,x,cue,lesson,origin):
        y = None if lesson['adjusted'] is None else cue['estimate']
        self.direct.entries.append((x['wrist'],y))


def study():
    return patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Visual,
                          episode=source.episode,offers=source.offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
