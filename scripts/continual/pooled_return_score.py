"""CL561. Reuse the CL546 criteria and exact replay with new memories."""
from pathlib import Path
from unittest.mock import patch
from . import pooled_return as job, return_memory_score as verify


def report():
    save = job.worker._write
    def write(path,d):
        for f in (__file__,verify.__file__):
            d['pins'][str(Path(f).resolve().relative_to(Path.cwd()))] = job.digest(f)
        save(path,d)
    with patch.multiple(verify,ROOT=job.ROOT,ROLES=job.ROLES,job=job),patch.object(job.worker,'_write',write):
        verify.report()


if __name__=='__main__':
    report()
