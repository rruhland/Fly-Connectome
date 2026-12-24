"""CL960. Cross an online player with a different ball on each recorded release."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import shaft_transfer as source
from .shaft_transfer import trial, job, prior

ROOT = Path('artifacts/cl960_rebound_cross')
ROLES = ('broad',)


def jobs(g):
    for (key, level, *rest), cal in source.jobs(g):
        yield (key, {None:None, .74:.83, .83:.74}[level], *rest), cal


@contextmanager
def experiment():
    # CL956's unmodified 'broad' resets steering for each release like CL957 'reset'.
    with patch.multiple(job.room, jobs=jobs, CAL=source.CAL), \
            patch.multiple(job, ROOT=ROOT, STATE=prior.STATE, ROLES=ROLES, bind=trial.bind), \
            patch.object(trial, 'ROLES', ROLES):
        yield


if __name__ == '__main__':
    with experiment():
        trial.generate(int(sys.argv[1]))
