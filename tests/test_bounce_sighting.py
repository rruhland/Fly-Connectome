"""Small two-clock descent followed by the lost table frame from a real drop."""
import numpy as np
import pytest

from scripts.continual.bounce_grip import Grip
from scripts.continual.bounce_sighting import Sighting


def observe(cls=Sighting,*,delta=0,skew=-.010,move=6.,reuse=False,shift=0.,**replay):
    blade = np.array([220.,335.,70.])
    texture = np.random.default_rng(86).integers(0,256,(390,470),dtype=np.uint8)
    times = []
    detector = cls(blade,timing=times,enabled=False,**replay)
    for i in range(8):
        t = i*.048
        moved = i==7
        times.append(times[-1] if moved and reuse else [t+skew,t+skew+.004])
        witness = [310.,60.+(move if moved else 0.),24.]
        mark = [220.,190.+(5.6 if moved else 0.),20.]
        if delta is not None:
            detector.frame = t,np.roll(texture,delta if moved else 0,axis=0),np.eye(2,3)
        height = detector.observe(t,mark,witness,blade[:2]+[0.,shift if moved else 0.])
    return detector,height


@pytest.mark.parametrize("delta,proof",[(0,"separate"),(-6,"separate"),(6,"attached"),(None,None)])
def test_small_descent_requires_image_evidence(delta,proof):
    prior,_ = observe(Grip,delta=delta)
    assert not prior.released
    candidate,height = observe(delta=delta)
    assert candidate.sightings[0][-1]==proof
    # A translating whole image can match the small finger template.
    # Require an independently stationary region above the held ball.
    assert candidate.released==(delta==0)
    if candidate.released:
        assert candidate.cue=="paired"
        assert height==pytest.approx((335.-195.6)*.020/20.-.026)
    replay,value = observe(delta=None,replay=candidate.events,checks=candidate.checks,
                           edges=candidate.edges,observations=candidate.observations,
                           sightings=candidate.sightings)
    replay.verify()
    assert value==height and replay.released==candidate.released


@pytest.mark.parametrize("change",[dict(reuse=True),dict(skew=-.043),dict(move=0.),
                                   dict(move=26.),dict(shift=5.)])
def test_do_not_use_stale_or_disagreeing_pair(change):
    trial,_ = observe(**change)
    assert not trial.released and not trial.sightings


def test_replay_must_match_both_image_clocks():
    live,_ = observe()
    with pytest.raises(ValueError,match="Sighting"):
        observe(delta=None,replay=live.events,checks=live.checks,edges=live.edges,
                observations=live.observations,sightings=live.sightings,skew=-.009)


def test_small_streak_does_not_extend_last_detection_or_acquire_from_blank():
    import cv2
    from scripts.bouncing.ready_views import PersistentStreak
    from scripts.continual.bounce_sighting_blur import small_recovery
    detector = PersistentStreak()
    blank = np.full((190,240,3),110,np.uint8)
    streak = blank.copy()
    cv2.ellipse(streak,(134,98),(13,23),0,0,360,(38,105,155),-1)
    assert small_recovery(detector,.05,streak) is None
    seed = detector.seed = (0.,(135.,72.,14.))
    assert small_recovery(detector,.05,blank) is None
    np.testing.assert_allclose(small_recovery(detector,.05,streak),(134.,98.,14.),atol=.2)
    assert detector.seed==seed
    assert small_recovery(detector,.12,streak) is None


def test_missing_table_mark_after_small_paired_motion_is_reported():
    from scripts.bouncing.sighting_audit import waiting
    entries = []
    for i in range(9):
        x = 220.
        t = 1.+i*.048
        mark = [x,190.+(4.8 if i==7 else 0.),13.9] if i<8 else None
        wrist = [310.,60.+(0. if i<7 else 5. if i==7 else 42.),25.]
        entries.append(dict(stamp=t,marks=[[x,335.],mark,wrist],wrist=[t,t]))
    item, = waiting(dict(profile="wait1",blade=[220.,335.,58.],rows=entries))
    assert item["arm_drop_radii"]==1.68
    assert item["preceding"]["radius_px"]==13.9
    assert item["preceding"]["table_m_s"]==.144
