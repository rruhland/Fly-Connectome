import json
from pathlib import Path

import pytest

pytest.importorskip('cv2')
from scripts.continual import passive_view as app


def sample(frames):
    return [((320.,v,20.),(320.,400.,76.)) for v in frames]


def test_preflight_estimate_and_new_observation():
    history = app.History()
    hold = [174.]*6
    a = history.observe(sample(hold+[190.,220.,280.,360.,330.,302.,307.]))
    assert a['ratio']==pytest.approx(.6)
    b = history.observe(sample(hold+[190.,220.,280.,360.,300.,246.,258.]))
    assert b['ratio']==pytest.approx(.8)
    assert b['predicted']==pytest.approx(a['observed'])
    assert b['prior']==1 and b['pooled']==pytest.approx(.5**.5)


def test_decline_hold_miss_and_moving_face():
    memory = app.History()
    held = sample([174.]*8)
    falling = sample([190.,220.,280.,360.])
    for stream in [held,held+falling+sample([401.]),held+falling+[(None,None)]*2,
                   held+falling+[((320.,300.,20.),(320.,380.,76.))]]:
        assert 'issue' in memory.observe(stream)
        assert not memory.squares


def test_saved_clips():
    root = Path('artifacts/cl1225_passive_view')
    results = app.review(sorted(root.glob('side-*.mp4')))
    assert len(results)==2
    for j,r in enumerate(results):
        assert r['prior']==j and abs(r['ratio']-.57)<.06
        assert r['held_frame']<r['low_frame']<r['peak_frame']
    json.dumps(results,allow_nan=False)


def test_no_capture_device():
    with pytest.raises(ValueError):
        app.review([Path('/dev/null')])
