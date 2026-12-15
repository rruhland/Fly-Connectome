"""CL253. Repeat CL251 with CL152 original starts and CL252's fixed training set."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
from . import serve_risk_score as prior,far_cue as archived
from .serve_transfer import cap,digest,_read,_write

ROOT = Path('artifacts/cl253_risk_repeat')
job = prior.transfer.job
base_games = cap.source.games


def games(files):
    files.update([Path(__file__),Path(archived.__file__)])
    yield from archived.entries('cl152_arc_games','stock',files)


@contextmanager
def context():
    with patch.multiple(cap,ROOT=ROOT),patch.object(cap.source,'games',games),patch.object(job,'ROOT',ROOT),\
         patch.object(prior.transfer,'ROOT',ROOT),patch.object(cap.cap,'ROOT',ROOT):
        yield


def verify():
    files = set()
    original = {p['card']['id'] for _,_,g in base_games(files) for p in g['points'] if p['windows']}
    with context():
        now = {p['card']['id'] for _,p,_,_ in cap.entries(files)}
    assert len(now)==32 and not now&original
    return files


if __name__=='__main__':
    verify()
    with context():
        for name,run in (('cuts',cap.run),('trial',job.run)):
            if name in sys.argv:
                cap.cap.batch(run,name)
