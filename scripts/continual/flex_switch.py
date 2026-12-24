"""CL953. Swap simulated flex only, preserving CL952's recorded calibration."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import body_recheck as prior
from .body_recheck import original as job, score

ROOT = Path('artifacts/cl953_flex_switch')
ROLES = ('broad', 'fixed', 'cold', 'wrong')
old_offers = job.room.offers


def offers(g):
    for key, level, angle, j in old_offers(g):
        yield dict(key, flex=not key['flex']), level, angle, j


@contextmanager
def experiment():
    with patch.multiple(job, ROOT=ROOT, STATE=prior.STATE, ROLES=ROLES), patch.object(job.room, 'offers', offers):
        yield


def verify(g):
    with experiment():
        return score.verify(g)


if __name__ == '__main__':
    with experiment():
        print('CPU', job.generate(int(sys.argv[1])))
