import json
from pathlib import Path

import pytest

from scripts.continual import cadence_transfer as learner, cadence_transfer_review as reader


def trajectory(uniform):
    path = []
    for i in range(6):
        physical = i if uniform or i<3 else i+.5
        t = .032*(i+.5*(i>=3))
        y = 300+2*physical+.2*physical**2+.03*physical**3
        path.append(learner.Frame(t,t+.01,y))
    return path


@pytest.mark.parametrize('uniform', [True, False])
def test_cubic_at_both_relative_clocks(uniform):
    frames = trajectory(uniform)
    assert not list(learner.intervals(frames[:-1]))
    window, = learner.intervals(frames)
    label = 'uniform' if uniform else 'locked'
    assert window['cubic'][label] == pytest.approx(0.)
    assert window['cubic']['vote']==label
    assert window['received']==frames[-1].read


def test_unknown_before_motion_or_with_tied_evidence():
    clock = learner.Clock()
    for w in learner.intervals([p._replace(y=306.) for p in trajectory(True)]):
        clock.observe(w)
    assert clock.choice is None
    for motion in (True, False):
        for w in learner.intervals(trajectory(motion)):
            clock.observe(w)
    assert clock.choice is None


def record():
    frames = trajectory(True)
    return dict(version=3,active=.1,exchanges=[dict(sampled=f.read) for f in frames],
                samples=[dict(sampled=f.read,stamp=f.stamp) for f in frames],
                marks=[[[0,f.y],None,None] for f in frames])


def test_reader_before_and_after_incomplete_exchange():
    data = record()
    assert reader.review(data)['cubic']['preference']=='uniform'
    del data['exchanges'][3]
    assert reader.review(data)['cubic']['preference'] is None


def test_missing_face_is_absent_evidence():
    data = record()
    data['marks'][2][0] = None
    result = reader.review(data)
    assert result['unavailable']==1 and not result['complete_windows']


def test_bad_frame_order_and_no_demo():
    data = record()
    data['samples'][1]['stamp'] = .3
    with pytest.raises(ValueError):
        reader.review(data)
    with pytest.raises(ValueError):
        reader.review(dict(record(),summary={'demo':True}))


def test_numeric_examples_are_readable():
    for i in (1,2):
        path = Path(f'artifacts/cl1280_paddle_future/sample-{i}.json')
        assert reader.review(json.loads(path.read_bytes()))['frames']>=6
