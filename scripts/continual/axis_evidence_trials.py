"""CL395. Same physical starts and prefix checks as CL394."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import axis_evidence as agent,direction_memory_trials as job
from .direction_memory_trials import _write,_read,digest

ROOT = Path('artifacts/cl395_axis_evidence')


def run(slot):
    def save(path,d):
        for f in (Path(__file__),Path(agent.base.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(job,ROOT=ROOT,skill=agent,ROLES=agent.ROLES,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
