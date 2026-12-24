import json
import numpy as np
import pytest

from scripts.continual import scene_vertical_score as score

cv2=pytest.importorskip("cv2")


def test_reference_rotation_and_missing_texture():
    scene=score.study.texture(19)[100:580,200:840]
    rot=cv2.getRotationMatrix2D((320,240),7.,1.)
    moved=cv2.warpAffine(scene,rot,(640,480))
    a,b=map(score.features,(scene,moved))
    assert score.features(np.zeros_like(scene)) is None
    mem=[dict(key=a,moments=[0.,1.])]
    pred,hit=score.recall(mem,b,[-7.,-7.,-7.])
    assert hit['rotation']==pytest.approx(-7,abs=.25)
    assert abs(pred['bank'])<.25 and pred['reversed']<-13.
    assert score.recall(mem,None,[1.])[0]['bank'] is None
    assert score.recall(mem,b,[])[0]['bank'] is None
    assert score.recall(mem,b,[1.])==score.recall(json.loads(json.dumps(mem)),b,[1.])


def test_no_foreign_lesson_or_identity_hint():
    a,b=[score.features(score.study.texture(i)[20:500,20:660]) for i in (30,32)]
    assert score.register(a,b) is None
    mem=[dict(key=a,moments=[0.,1.]),dict(key=b,moments=[1.,1.])]
    pred,hit=score.recall(mem,a,[2.])
    assert hit['index']==0 and pred['latest'] is None and pred['bank']==pytest.approx(2.)
    assert pred['previous']==pytest.approx(-43.)
    assert score.learn(mem,a,[dict(obs=dict(samples=[],allowed=False))])==mem


def test_all_offers_including_unresolved():
    d=json.loads((score.study.ROOT/'results.json').read_text())
    assert score.grade(d['rows'])=={k:d[k] for k in ('passed','bygroup','scores')}
    assert d['passed'] and len(d['rows'])==40
    assert d['scores']['later']['bank']['within']==27
    assert d['scores']['novel']['bank']['available']==0
    assert len(d['waits'])==4 and all(not v['allowed'] for v in d['waits'])
