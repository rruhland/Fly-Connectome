"""CL280. Reuse the common native comparison with an expanded decision set."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import joint_repeat as repeat,signal_credit as policy
from .joint_repeat import job,prior
from .joint_trials import digest,_read,_write

ROOT = Path('artifacts/cl280_signal_credit')


def inputs(files):
    yield from job.inputs(files)
    for _,*row in repeat.inputs(files):
        yield 2,*row


def run(slot):
    files = {Path(m.__file__) for m in (prior,prior.session,prior.test,repeat,policy.original)}
    for root in (job.ROOT,repeat.ROOT):
        f = root/'results.json'
        assert all(digest(k)==v for k,v in _read(f)['pins'].items())
        files.add(f)
    with patch.object(job,'agent',policy):
        job.run(slot,ROOT,inputs,(15,13,12),files|{Path(__file__)})


if __name__=='__main__':
    run(int(sys.argv[1]))
