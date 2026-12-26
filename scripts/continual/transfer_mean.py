"""CL1193. Retain table experience while reopening the fit to the current arm."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import grip_pose_play as prior,body_diversity as body,body_recheck as trained
from .grip_pose_play import play,desk

ROOT = Path('artifacts/cl1193_transfer_mean')
ROLES = ('mean','generic','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('measured')
        self.model_source = role
        if role=='startup':
            self.method = 'startup'


@contextmanager
def setup(g):
    with prior.setup(g):
        original = play.episode
        cold = body.prior(json.loads(trained.STATE.read_text()),'cold')
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    estimate = cold if learner.model_source=='generic' else header['response']
                    header = dict(header,response=dict(mean=estimate['mean'],P=cold['P']))
                return engine(header,sample)
            with original(send,g,item,last,learner) as out:
                yield out
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    screening = ROOT.parent/'cl1192_body_evidence/results.json'
    if not all(json.loads(screening.read_text())['checks']['mean'].values()):
        raise ValueError('Mean transfer did not pass the matched forecast test')
    with setup(g):
        play.generate(g)
