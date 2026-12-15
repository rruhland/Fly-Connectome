"""CL182. New camera views for a catalog of previously verified table games."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import jaw_views as old
from .jaw_views import render, archive, _read, _write, digest

ROOT = Path('artifacts/cl182_jaw_games')


def capture(slot):
    roster = old.roster
    with (patch.multiple(old,ROOT=ROOT,roster=lambda _:roster(18200)),
          patch.object(render.drop,'ROOT',archive.ROOT),patch.object(render,'TOOLS',archive.job.TOOLS)):
        old.capture(slot)
    path = ROOT/f'views-{slot}.json'
    m = _read(path)
    m['pins'][str(Path(__file__).relative_to(Path.cwd()))] = digest(__file__)
    _write(path,m)


if __name__=='__main__':
    assert _read(old.ROOT/'results.json')['passed']
    capture(int(sys.argv[1]))
