import json
from pathlib import Path

import pytest

pytest.importorskip('cv2')
from scripts.continual import partial_view as app


def clipped():
    # Time is arbitrary. Height 12 at t=0 and coefficient .25.
    heights = [12-.25*t*t for t in range(2,7)]+[.15,2.1,3.5,4.32,3.9]
    return [((320.,374.-h*20,20.),(320.,400.,76.)) for h in heights]


def test_recover_missing_release_and_keep_last_valid_drop():
    history = app.History()
    a = history.observe_clip(clipped())
    assert a['method']=='fall' and a['ratio']==pytest.approx(.6)
    moved = clipped()
    moved[-2] = moved[-2][0],(340.,400.,76.)
    assert 'issue' in history.observe_clip(moved)
    b = history.observe_clip(clipped(),[1.5+.031*t for t in range(10)])
    assert b['prior']==1 and b['latest']==pytest.approx(a['observed'])
    assert b['frozen']!=pytest.approx(b['observed'])


def test_incomplete_or_corrupt_clip_does_not_update():
    history = app.History()
    for marks in (clipped()[:-1],clipped()[2:],[],clipped()[:1]*12):
        assert 'issue' in history.observe_clip(marks)
    for times in ([0]*10,list(range(8)),[*range(9),float('nan')]):
        with pytest.raises(ValueError):
            history.observe_clip(clipped(),times)
    assert not history.squares


def test_video_automatic_timestamps(tmp_path):
    source = Path('artifacts/cl1230_partial_view/late.mp4')
    local = tmp_path/source.name
    local.write_bytes(source.read_bytes())
    first = app.review([local])[0]
    assert first['method']=='fall' and first['ratio']==pytest.approx(.66,abs=.04)
    n = sum(1 for _ in app.held.images(local))
    (tmp_path/'late.mp4.times.txt').write_text('\n'.join(str(i/30) for i in range(n)))
    timed = app.review([local])[0]
    assert timed['timing']=='file' and timed['ratio']==pytest.approx(first['ratio'])
    json.dumps(timed,allow_nan=False)
