from copy import deepcopy
from io import StringIO
import json
import numpy as np
import pytest

from scripts.continual import face_gap as face, ball_gap as ball
from scripts.continual import axis_trust, view_return, paddle_future


def sample(i=1):
    return json.loads((paddle_future.PRIOR.parent/f'sample-{i}.json').read_text())


def weights(model):
    return json.loads(model.PRIOR.read_text())


def test_hidden_paddle_never_teaches_even_after_reappearance():
    a,b = face.Session(weights(face)),face.Session(weights(face))
    r = sample()
    raw = a.drop(r,face.gap(0))
    for s,m in zip(r['samples'],r['marks'],strict=True):
        if .1<=round(s['stamp']-r['active'],9)<.36:
            m[0] = None
    hidden = b.drop(r)
    assert [r['estimate'] for r in raw['events']]==[r['estimate'] for r in hidden['events']]
    assert a.drop(sample(2))==b.drop(sample(2))
    assert face.grade([r for r in hidden['events'] if r['target'] is None])['predicted']==7


def test_frame_time_and_arrival_are_distinct():
    r = sample()
    changed = deepcopy(r)
    for e in changed['exchanges']:
        if e['sampled']-r['active']>.23:
            e['q'][2] += .1
            e['ref'][0] -= .02
    a,b = (face.Session(weights(face)).drop(x)['events'] for x in (r,changed))
    assert all(p==q for p,q in zip(a,b,strict=True) if p['delivery']<=.23)
    assert a[-1]!=b[-1]
    assert face.features([0.],[np.zeros(8)],.20,.12) is None


def test_log_review_and_view_assignment(tmp_path):
    f = tmp_path/'sample.json'
    r = sample()
    f.write_text(json.dumps(r))
    assert face.review([f])[0]['score']['scored']==7
    with pytest.raises(ValueError):
        face.review([f,f])
    mem = view_return.Views(weights(face))
    mem.drop(r)
    assert mem.selected==0
    other = deepcopy(r)
    for m in other['marks']:
        if m[0]:
            m[0][0] += 40
    mem.drop(other)
    assert mem.selected==1
    mem.drop(r)
    assert mem.selected==0
    assert mem.drop(dict(r,active=None))['state']=='inactive'
    assert mem.drop(dict(r,marks=[[None]*3 for _ in r['marks']]))['state']=='missing rest view'
    r['marks'][0][0] = [650,2]
    with pytest.raises(ValueError):
        mem.drop(r)


def stream():
    csv = 'id,read_ms,frame_ms,gap_r,dx_r\n'+''.join(f'1,{32*j},{32*j-10},{4+j%4},{j*.2}\n' for j in range(20))
    return StringIO(csv)


def test_ball_predictions_and_model_confidence_ignore_withheld_targets():
    _,marks = next(ball.return_track.read(stream()))
    moved = [type(m)(m.frame,m.read,10,12) if j>=3 and (j-3)%7<2 else m for j,m in enumerate(marks)]
    for cls in (ball.Tracker,axis_trust.Confidence):
        a,b = cls(weights(ball)),cls(weights(ball))
        p,q = a.drop(marks,3),b.drop(moved,3)
        assert len(p)==len(q)==6
        assert p[0]['target']!=q[0]['target']
        assert [r['estimate'] for r in p]==[r['estimate'] for r in q]
        assert a.drop(marks,5)==b.drop(marks,5)
    for direct,mixed in zip(ball.Tracker(weights(ball)).drop(marks,3),
                            axis_trust.Confidence(weights(ball)).drop(marks,3),strict=True):
        for k,v in direct['estimate'].items():
            np.testing.assert_allclose(v,mixed['estimate'][k])


def test_long_loss_abstains_and_never_counts_as_a_label():
    _,marks = next(ball.return_track.read(stream()))
    missing = [type(m)(m.frame,m.read,None,None) if j>=5 else m for j,m in enumerate(marks)]
    rows = ball.Tracker(weights(ball)).drop(missing)
    assert ball.grade(rows)==dict(offered=15,visible=0,estimated=3,scored=0,mae={})
    assert rows[0]['estimate'] and not rows[-1]['estimate']
    with pytest.raises(ValueError):
        ball.Tracker(weights(ball)).drop(marks[::-1])
    assert list(ball.review(stream()))[0]['score']['scored']==6
