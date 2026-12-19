"""CL601. Change registered optics without changing the paired physical case."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import update_transfer as prior

ROOT = Path('artifacts/cl601_view_swap')
RIGS = prior.RIGS[::-1]


def run(i):
    for block in range(2):
        folder = ROOT/str(block)
        with (patch.object(prior.runner,'condition',lambda k:prior.condition(block,k)),
              patch.object(prior.learned.source.prior,'RIGS',RIGS)):
            prior.runner.run(i,folder,('half',),prior.job.transform,(Path(__file__),ROOT/'PROTOCOL.md')+tuple(
                Path(m.__file__) for m in (prior,prior.job,prior.job.job,prior.job.experiment,
                                           prior.views,prior.job.source,prior.learned)))


if __name__=='__main__':
    run(int(sys.argv[1]))
