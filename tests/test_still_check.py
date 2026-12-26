import json
from zipfile import ZipFile
import cv2
import numpy as np
import pytest
from scripts.continual import still_check as reader


def example():
    with ZipFile(reader.ROOT/'still-check.zip') as kit:
        side,hand = [[kit.read(f'example/{k}/{i}.jpg') for i in range(5)] for k in ('side','wrist')]
    return side,hand,json.loads((reader.ROOT/'model.json').read_text())


def test_raw_view_features_and_paired_model():
    side,hand,policy = example()
    result = reader.review(side,hand,policy)
    expected = json.loads((reader.ROOT.parent/'cl1422_two_stills/results.json').read_text())['tests']['independent'][0]
    assert result['estimate']['apparent_degrees']==pytest.approx(expected['pred']['both'],abs=1.e-9)
    for batch,key in [(side,'external'),(hand,'wrist')]:
        info,x = reader.read(batch,key=='wrist')
        assert info==dict(count=5,distinct=5,flags=[])
        np.testing.assert_allclose(x,expected[key],rtol=0,atol=1.e-9)


def test_no_estimate_for_broken_sequences():
    side,hand,policy = example()
    assert reader.review(side,[hand[0]]*5,policy)['estimate'] is None
    blank = cv2.imencode('.png',np.zeros((480,640,3),np.uint8))[1].tobytes()
    assert reader.review([blank]+side[1:],hand,policy)['estimate'] is None
    first = cv2.imdecode(np.frombuffer(side[0],np.uint8),cv2.IMREAD_COLOR)
    shifted = cv2.imencode('.png',np.roll(first,8,axis=1))[1].tobytes()
    result = reader.review([shifted]+side[1:],hand,policy)
    assert result['estimate'] is None
    assert 'paddle center moved more than three pixels' in result['side']['flags']
    with pytest.raises(ValueError):
        reader.read(side[:3],False)
    with pytest.raises(ValueError):
        reader.read([b'unreadable']+side[1:],False)
    with pytest.raises(ValueError):
        reader.feature(first.transpose(1,0,2),True)


def test_comparison_depends_only_on_public_examples():
    *_,policy = example()
    assert set(policy)=={'models','examples'}
    assert np.shape(policy['examples'])==(88,11)
    assert not reader.compare(policy['examples'][0],policy)['unfamiliar']
    assert reader.compare([1.e5]*11,policy)['unfamiliar']
