from pathlib import Path
from unittest.mock import patch
import pytest

from scripts.continual import held_frame as tool,release_span as study,release_span_score as score

ROOT = Path('artifacts/cl1189_held_frame')


@pytest.mark.parametrize('seed',[118401,118403])
def test_camera_disagreement_on_upper_crop(seed):
    side,wrist = [tool.view.images(ROOT/f'{seed}-{name}.png') for name in ('side','wrist')]
    result = tool.review(side,wrist)
    assert 'side_only_missing' in result['flags'] or 'top' in result['flags']
    assert 'stability' in result['flags']
    assert result['wrist']['counts']['ball']==1 and result['side']['counts']['paddle']==1


def test_visible_center_still_needs_margin_and_edge():
    side = dict(latest=dict(ball_px=[300,25,20],face_px=[310,340],edges=[True,False],steady=True),
                counts=dict(duplicates=0))
    wrist = dict(latest=dict(ball_px=[180,128,18]),counts=dict(ball=10,duplicates=0))
    with patch.object(tool.view,'inspect',side_effect=[side,wrist]):
        result = tool.review(None,None)
    assert result['flags']==['top','edge'] and result['top_margin_px']==-1
    side['latest'].update(edges=[True,True],ball_px=[300,50,20])
    with patch.object(tool.view,'inspect',side_effect=[side,wrist]):
        assert not tool.review(None,None)['flags']


def test_hand_height_never_enters_the_joint_or_grip_update():
    for k,offset in study.SHIFTS.items():
        memory = study.Memory(k)
        assert memory.hand_delta==offset
        assert memory.direction==1 and memory.shift()==0. and memory.drive
        assert not memory.room and memory.role=='nearest'
    with pytest.raises(KeyError):
        study.Memory('outside')


def test_nonstarts_remain_in_height_statistics():
    blank = dict(n=1,side=0,wrist=1)
    row = dict(held=blank,falling=blank,started=False,lead=None)
    d = score.summarize([row,dict(row,started=True,actual=65.,lead=55.)])
    assert (d['n'],d['starts'],d['actual'],d['lead'])==(2,1,65.,55.)
    assert d['held']==dict(n=2,side=0,wrist=2) and d['minimum'] is None
