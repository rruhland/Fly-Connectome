"""CL1122. Keep the viewing direction while shortening subsequent joint travel."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import drifting_desk as desk
from .drifting_desk import play,prior,source,ROLES

ROOT = Path('artifacts/cl1122_centered_setup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def center(axes):
    a,b = np.rint(axes).astype(int)
    small,extra = divmod(int(sum(b[1:4])),3)
    b[1:4] = small+(np.arange(3)<extra)
    return [a,b]


def calibration():
    fit = source.base.start.fit
    axes = json.loads((fit.ROOT/'results.json').read_text())['model']['axes']
    return fit.commands(center(axes),'learned')


@contextmanager
def setup():
    with (desk.setup(),patch.object(source.base,'calibration',calibration),patch.object(play,'ROOT',ROOT)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
