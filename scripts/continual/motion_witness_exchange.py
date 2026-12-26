"""CL1566 post hoc diagnostic. Capture the four alternative arms and incoming flights."""
from pathlib import Path
from unittest.mock import patch
import sys

from .motion_witness import ROOT
from . import signed_response_archive as archive


def points(slot, files):
    assert slot == 0
    path = ROOT/'followup.json'
    files.update([path, ROOT/'EXCHANGE.md', Path(__file__)])
    follow = archive.read(path)
    assert all(archive.digest(k) == v for k, v in follow['pins'].items())
    for key, source in [('CL909', 'cl909_intercept_games/unit'), ('CL914', 'cl914_stroke_replication/fixed')]:
        source = Path('artifacts')/source/'live-2.json.gz'
        files.add(source)
        ids = {r['id']: r['leg']+1 for r in follow['records'][key]
               if 'next_paid' in r and len(set(r['next_paid'])) > 1}
        for g in archive.read(source)['games']:
            p, = g['points']
            uid = p['card']['id']
            if uid in ids:
                j = ids.pop(uid)
                r = g['requests'][j]
                yield uid, p, {r['tick']: (j, r)}
        assert not ids


def context(capture):
    return patch.multiple(capture, ROOT=ROOT, points=points)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    from . import offer_capture as capture
    with context(capture):
        capture.capture(0)
