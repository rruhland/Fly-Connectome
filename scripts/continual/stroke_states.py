"""CL917. Recover all native decision states from two previously replayed panels."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import stroke_replication as source, offer_capture as capture

ROOT = Path('artifacts/cl917_stroke_attribution')
PANELS = (source.PRACTICE, source.ROOT/'carry/live-0.json.gz')


def points(slot, files):
    files.update((Path(__file__), Path(source.__file__)))
    for panel, path in enumerate(PANELS):
        d = source.train.load(path, files)
        summary = source.train.load(path.parents[1]/'results.json', files)['stats']['carry']
        assert d['role'] == 'carry' and len(d['games']) == 24
        for i, g in enumerate(d['games']):
            if i % 4 != slot:
                continue
            p, = g['points']
            assert g['complete'] and p['reason'] == 'arm_fault'
            assert g['returns'] == summary['scores'][i] == p['closing_count']
            save = {r['tick']: (j, r) for j, r in enumerate(g['requests'])}
            assert len(save) == p['offers'] == 1+g['returns']
            yield 24*panel+i, p, save


def cases(slot, files):
    with patch.multiple(capture, ROOT=ROOT, points=points):
        yield from capture.cases(slot, files)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    with patch.multiple(capture, ROOT=ROOT, points=points):
        capture.capture(int(sys.argv[1]))
