"""CL1165. Learn the faster side of the distribution of observed rebounds."""
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch
from . import short_margin as prior,restart_law as donor
from .short_margin import play,desk

ROOT = Path('artifacts/cl1165_fast_flights')
ROLES = ('mean','lower','fixed')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def lower(values):
    x = sorted(values)
    if not x:
        raise ValueError('Need a rebound history')
    n = len(x)
    return (2*sum(x[:n//2])+(x[n//2] if n%2 else 0.))/n


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('wide')
        self.rule = role
        if role!='fixed':
            self.method_law = 'mean'

    def predict(self):
        if self.rule=='fixed':
            return lower(donor.archive())
        values = self.response_law.values
        return lower(values) if self.rule=='lower' else mean(values)


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
