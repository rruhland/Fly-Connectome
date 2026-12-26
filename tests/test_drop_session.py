from pathlib import Path

import pytest
pytest.importorskip('cv2')
from scripts.continual import drop_session as app


def marks(ys):
    return [(None if y is None else (320.,y,20.),(320.,400.,76.)) for y in ys]


def test_held_predictions_and_unfinished_observations():
    hold = [174.]*7
    a = hold+[175.,190.,220.,280.,360.,330.,302.,307.]
    b = hold+[190.,220.,280.,360.,300.,246.,258.]
    rows = app.session(marks(a+[None]*3+b+[None]*3+a[:-1]))['rows']
    assert len(rows)==3
    assert rows[0]['forecast']<rows[0]['low_frame']==11
    assert rows[0]['ratio']==pytest.approx(.6)
    assert rows[1]['latest']==pytest.approx(rows[0]['observed'])
    assert rows[1]['ratio']==pytest.approx(.8)
    assert rows[2]['prior']==2 and 'issue' in rows[2] and 'ratio' not in rows[2]


def test_missing_frames_cannot_teach_and_second_bounce_needs_new_hold():
    prefix = [174.]*6+[195.,230.,None,None]
    fall = [190.,220.,280.,360.,330.,302.,307.]
    report = app.session(marks(prefix+[None]*4+[174.]*7+fall+fall))
    assert len(report['rows'])==2
    assert report['learned']==1 and report['rows'][1]['prior']==0
    assert not app.session(marks([174.]*75))['rows']
    with pytest.raises(ValueError):
        app.session([])


def test_repeated_stills_cannot_be_used_as_hold(tmp_path):
    image = app.cv2.imread('artifacts/cl1200_frame_fit/0-original-high.png')
    for i in range(8):
        assert app.cv2.imwrite(str(tmp_path/f'{i}.png'),image)
    report = app.review(tmp_path)
    assert report['duplicates']==7 and not report['holds'] and not report['rows']


def test_saved_session_and_independent_wrist_view(tmp_path):
    picture = Path('artifacts/cl1189_held_frame/118403-wrist.png')
    (tmp_path/picture.name).write_bytes(picture.read_bytes())
    report = app.review(Path('artifacts/cl1233_drop_session/session.mp4'),tmp_path)
    assert report['learned']==4 and len(report['rows'])==6
    assert [row['prior'] for row in report['rows']]==[0,1,2,2,3,4]
    assert report['wrist']['counts']['total']==1
    assert 'ratio' not in report['rows'][2] and 'ratio' not in report['rows'][5]
