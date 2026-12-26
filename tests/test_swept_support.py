import gzip
import json

import numpy as np
import pytest

from scripts.continual import swept_support_score as study
from scripts.continual.swept_support import Support,decisions


def test_local_appearance_and_downward_motion():
    def frame(hand):
        im = np.full((140,180,3),171,dtype=np.uint8)
        im[10:hand,43:70] = [80,110,144]
        im[10:hand,110:138] = [80,110,144]
        return im
    actor = Support()
    for t in range(5):
        assert actor.observe(t*.03,frame(70),(90,60,20),t*.03) is None
    free = actor.observe(.15,frame(70),(90,93,20),.16)
    held = actor.observe(.18,frame(102),(90,93,20),.19)
    assert decisions(free)['local']
    assert not decisions(held)['local']
    assert not decisions(free)['swap']


def test_missing_pause_or_future_observation():
    actor = Support()
    im = np.zeros((10,10,3),dtype=np.uint8)
    assert actor.observe(.04,im,None,.05) is None
    for t in [.04,.066]:
        with pytest.raises(ValueError):
            actor.observe(t,im,None,.06)
    assert not decisions(None)['local']


def test_paired_starts_and_exact_cue_frames():
    rows = []
    for g in range(8):
        block = json.loads(gzip.decompress((study.ROOT/f'room-{g}.json.gz').read_bytes()))['rows']
        assert len({r['prefix'] for r in block})==1
        rows.extend(block)
    assert len(rows)==72
    result = json.loads((study.ROOT/'results.json').read_bytes())
    for gate in ('ready','research'):
        for r in rows:
            assert all(t is None or t==r[gate] for t in study.outcomes(r,gate).values())
        report = json.loads(json.dumps(study.report(rows,gate)))
        assert report==result['stats'][gate]
