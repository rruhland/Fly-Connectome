from unittest.mock import patch

import cv2
import numpy as np
import pytest

from scripts.continual import frame_space as angle,frame_space_score as images
from scripts.continual import frame_play as study,frame_fit as size,frame_fit_score as testbed


def test_abstain_on_unseen_face_and_invalid_input():
    im = np.zeros((480,640,3),np.uint8)
    report = size.fit(im)
    assert report['direction']=='unknown' and report['degrees'] is report['back_mm'] is None
    assert images.applied(report,'guided',.2)==0.
    for invalid in (im.astype(float),im[:460],im[:,:,0],im.transpose(1,0,2)):
        with pytest.raises(ValueError):
            size.fit(invalid)


def test_saved_examples_quiet_and_opposite_angles():
    def read(i,which):
        p = images.ROOT/f'{i}-{which}.png'
        return angle.guide(cv2.imread(str(p)))
    assert read(0,'before')['degrees']<0 and read(1,'before')['degrees']>0
    assert all(read(i,'after')['direction']=='keep' for i in (0,1))


def test_adjustment_only_from_observation():
    assert images.applied(dict(degrees=3.1),'original',.4)==0
    for mode in ('startup','guided'):
        assert images.applied(dict(degrees=3.1),mode,.4)==3.5
    assert images.applied(dict(degrees=-1.),'fixed',.4)==5.4
    assert images.applied(dict(degrees=0.),'guided',-.4)==0


def test_distance_projection_and_preserve_margin():
    im = np.zeros((480,640,3),np.uint8)
    def use(y,r):
        with patch.object(angle.marks,'black_face',return_value=(np.array([320,y]),np.diag([r*r,400]))):
            return size.fit(im)
    assert use(411.,72.)['direction']=='keep'
    assert use(430.,72.)['direction']=='down'
    correction = use(380.,90.)
    assert correction['back_mm']==pytest.approx(114.,abs=.1)
    assert correction['direction']=='up'
    lens = images.optics.Rig().table()
    point = lens.eye+lens.axes[2]*(.076*540/90)
    q = testbed.moved(lens,correction['back_mm'],0.)
    assert np.linalg.norm(point-q.eye)==pytest.approx(.076*540/72)
    np.testing.assert_allclose(q.project(point),[319.5,239.5])


def test_schedule_controls_and_unseen_releases():
    keys = set()
    for g in range(4):
        batch = list(study.offers(g))
        assert len(batch)==9 and batch[-1][0][1] is None
        assert sorted(t[0][1] for t in batch[:-1])==sorted(study.prior.LEVEL*2)
        assert batch[0][0][2]==batch[6][0][2]!=batch[3][0][2]
        keys.update(t[0][0]['seed'] for t in batch)
        assert abs(study.scatter(g))<=.55
    assert keys==set(range(119901,119937))
    for role in study.ROLES:
        m = study.Memory(role)
        assert m.direction==1 and m.drive and not m.adapt_release and not m.room
        assert (m.method=='startup')==(role=='startup')
