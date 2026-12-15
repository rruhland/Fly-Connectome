"""CL150. Capture complete CL144 earned prefixes for early motion tests."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import high_capture as cap, wrist_grid_score as grid
from .high_capture import _read,_write,digest

ROOT = Path('artifacts/cl150_upright')
PLAN = ROOT/'PROTOCOL.md'
LEAD = 14


def points(files):
    prior,_,src = grid.load()
    files.update(src)
    files.update([Path(__file__).with_name('high_capture.py'),Path(grid.__file__)])
    for i in np.flatnonzero(prior['index'][:,-1]>0):
        g,j,s,n,p,k = prior['index'][i]
        source = grid.optical.new if g else grid.optical.old
        path = source.source(j,s,n)
        files.add(path)
        z = _read(path)['points'][p]
        assert len(z['windows'][k]['pre'])==LEAD
        yield int(i),int(k),z


def run(slot,core):
    with patch.multiple(cap,PLAN=PLAN,LEAD=LEAD,points=points,__file__=__file__):
        cap.run(slot,core)


def batch(fn,stem):
    with patch.object(cap,'ROOT',ROOT):
        cap.batch(fn,stem)


if __name__=='__main__':
    batch(run,'cuts')
