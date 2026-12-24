"""Matched CL960 drop runner. Only the evaluator selects the ball response."""
from contextlib import contextmanager
from unittest.mock import patch
import sys

from .rebound_cross import source, job, trial, prior

bind = trial.bind


def jobs(g, level):
    for (key, value, *rest), cal in source.jobs(g):
        yield (key, level if value is not None else None, *rest), cal


@contextmanager
def experiment(root, script, roles, level=.74):
    def tagged(engine, g, role):
        def send(header, sample):
            return engine(dict(header, treatment=role) if header is not None else None, sample)
        return bind(send, g, 'broad')
    with patch.multiple(job.room, jobs=lambda g: jobs(g, level), CAL=source.CAL), \
            patch.multiple(job, ROOT=root, SCRIPT=script, STATE=prior.STATE, ROLES=roles, bind=tagged), \
            patch.multiple(trial, ROLES=roles, bind=tagged):
        yield


def run(root, script, roles, level=.74):
    with experiment(root, script, roles, level):
        trial.generate(int(sys.argv[1]))
