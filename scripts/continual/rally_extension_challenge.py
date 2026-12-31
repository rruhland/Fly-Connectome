"""CL1974. CL914 development comparison after the first practice pilot."""
from pathlib import Path
import sys

from . import rally_extension_pilot as pilot
from .rally_extension_court import ROOT, pins

PLAN = ROOT/'CHALLENGE.md'
LOCK = '806aa3f6c43ad449186f88196f2da91c06cfe89285d65634b5b65cd13ffa4999'
OUT = ROOT/'challenge.json.gz'


def required():
    assert pins([PLAN])[str(PLAN)] == LOCK
    pairs = [line.split('|')[1:3] for line in PLAN.read_text().splitlines()
             if line.startswith(('| scripts/', '| artifacts/'))]
    expected = {path.strip(): digest.strip() for path, digest in pairs}
    assert len(expected) == 4 and pins(expected) == expected
    return {Path(p) for p in expected} | {Path(__file__), PLAN}


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    files = required()
    bank = pilot.live.load(files)[1]
    pilot.run(914, OUT, files, bank)
