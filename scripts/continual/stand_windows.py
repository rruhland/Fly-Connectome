"""Recompute CL025 at the corrected stand depth."""
from unittest.mock import patch
from . import mount_window as m
from .stand import ROOT,PLAN,DELTA

DATA = ROOT/'windows.npz'


def run():
    with patch.multiple(m,ROOT=ROOT/'geometry',PLAN=PLAN,DATA=DATA,
                        OFFSETS=dict(standard=m.OFFSETS['standard'],stand=DELTA.tolist())):
        m.ROOT.mkdir(exist_ok=True)
        m.capture()


if __name__=='__main__':
    run()
