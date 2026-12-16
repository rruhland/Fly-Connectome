"""Check independently rebuilt CL322 native results without replacing its files."""
import sys
from unittest.mock import patch
from . import rate_basis_trials as job


def compare(path,data):
    old = job._read(path)
    for x in (data,old):
        del x['cpu']
        for r in x['rows']:
            del r['ns']
    assert old==data
    print('Reproduced',path,flush=True)


if __name__=='__main__':
    with patch.object(job,'_write',compare):
        job.run(int(sys.argv[1]))
