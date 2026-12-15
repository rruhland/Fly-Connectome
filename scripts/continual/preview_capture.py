"""CL126. Reuse CL125 native prefix checks with the complete arrival list."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import high_capture as cap
from .high_capture import b,_read,_write,digest

ROOT = Path('artifacts/cl126_preview')
PLAN = ROOT/'PROTOCOL.md'
LEAD = 14


def points(files):
    checks = b.ROOT/'checks.json'
    files.update([checks,b.DATA,Path(__file__).with_name('high_capture.py')])
    assert all(digest(k)==v for k,v in _read(checks)['pins'].items())
    with np.load(b.DATA) as f:
        for i,(panel,n,j,k,u) in enumerate(f['index']):
            folder = b.PANELS[panel][1]
            path = folder/f'fixed-{j:02}.json.gz'
            files.update([path,folder/'fixed.json'])
            assert digest(path)==_read(folder/'fixed.json')['files'][j]
            p = _read(path)['points'][k]
            assert len(p['windows'][u]['pre'])==LEAD
            yield i,int(u),p


def run(slot,core):
    with patch.multiple(cap,PLAN=PLAN,LEAD=LEAD,points=points,__file__=__file__):
        cap.run(slot,core)


def batch(fn,stem):
    with patch.object(cap,'ROOT',ROOT):
        cap.batch(fn,stem)


if __name__=='__main__':
    batch(run,'cuts')
