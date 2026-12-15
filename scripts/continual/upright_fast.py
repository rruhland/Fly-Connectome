"""CL150. Keep input 11 by starting after the opponent strike."""
from pathlib import Path
from unittest.mock import patch
from . import upright_capture as original
from .upright_capture import cap,ROOT,PLAN,LEAD


def points(files):
    files.update([ROOT/'AMENDMENT.md',Path(original.__file__)])
    for i,k,p in original.points(files):
        cap.LEAD = LEAD-int(i==11)
        if i==11:
            w = p['windows'][k]
            assert w['pre'][0]['x'][1]>.15
            w['pre'] = w['pre'][1:]
        yield i,k,p


def run(slot,core):
    with patch.multiple(cap,PLAN=PLAN,LEAD=LEAD,points=points,__file__=__file__):
        cap.run(slot,core)


if __name__=='__main__':
    original.batch(run,'cuts')
