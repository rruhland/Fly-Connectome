"""CL485. Test conditional reuse on changes close to observational noise."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import tool_identity as job

ROOT = Path('artifacts/cl485_small_slip')
MOUNTS = (.099, .083, -.099, -.083)


@contextmanager
def context():
    from . import achieved_drop as base
    write = base._write

    def save(path, data):
        for f in (Path(job.__file__), Path(__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path, data)

    with patch.multiple(job, ROOT=ROOT, MOUNTS=MOUNTS), patch.object(base, '_write', save):
        yield


if __name__=='__main__':
    with context():
        job.run(int(sys.argv[1]))
