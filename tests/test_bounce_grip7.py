"""Hand release regression at a 20 Hz camera cadence, with public scalar replay."""
import pytest

from scripts.continual.bounce_grip7 import GuardedGrip
from scripts.continual.bounce_measured import GuardedGap


def observe(g,i,y=250.,w=60.,stamp=None):
    t = .048*i
    wt = t if stamp is None else stamp
    g.timing.append(None if w is None else [wt,wt+.002])
    return g.observe(t,[380.,y,14.],None if w is None else [310.,w,20.],[380.,358.])


def candidate(factory=GuardedGrip,*,support="attached",partial=False):
    lock,first,last = (i*.048 for i in (8,9,10))
    gaps = [[first,lock,first,support]]
    seen = [dict(stamp=last,source=lock,down=17/14,attached=False,
                 texture=.625 if partial else None,outline=.625 if partial else None)]
    g = factory([380.,358.,57.],timing=[],enabled=False,replay=[],checks=[],
                edges=[],gaps=gaps,observations=seen)
    for i in range(9):
        observe(g,i)
    observe(g,9,257.,64.)
    assert not g.released
    return g


def test_hand_motion_previously_escaped_from_gap_check_into_table_trigger():
    old = candidate(GuardedGap,partial=True)
    observe(old,10,267.,68.)
    old.verify()
    assert old.released and old.cue=="table"
    g = candidate(partial=True)
    assert observe(g,10,267.,68.) is None
    g.verify()
    assert not g.released and g.rest is None and g.rejected==10*.048
    assert g.vetoes[-1][1]=="prior attachment"
    for i in range(11,20):
        observe(g,i)
    assert g.rest is not None
    observe(g,20,267.,68.)
    assert g.released and g.cue=="table"
    g.verify()


@pytest.mark.parametrize("current,stamp",[(68.,None),(None,None),(85.,9*.048)])
def test_attachment_requires_fresh_descent_in_both_views(current,stamp):
    g = candidate()
    observe(g,10,267.,current,stamp)
    assert not g.released and g.anchor is None and not g.pair
    g.verify()


def test_measured_departure_clears_old_evidence_on_same_frame():
    g = candidate(partial=True)
    assert observe(g,10,267.,85.) is not None
    assert g.released and g.cue=="table" and not g.vetoes
    g.verify()


def test_weak_joint_texture_and_outline_require_measured_disagreement():
    for wrist,expected in ((68.,False),(85.,True),(None,True)):
        g = candidate(support="separate",partial=True)
        observe(g,10,267.,wrist)
        assert g.released==expected
        g.verify()


def test_no_extra_wait_for_ordinary_table_descent_or_mid_stroke_interruption():
    g = candidate(support="separate")
    observe(g,10,267.,68.)
    assert g.released and g.cue=="table"
    observe(g,11,278.,None)
    assert g.released
    g.verify()


@pytest.mark.parametrize("side",[-1,1])
def test_switch_from_repeated_off_center_marks_is_not_a_continuous_fall(side):
    for cls,count,expected in ((GuardedGap,2,True),(GuardedGrip,1,True),(GuardedGrip,2,False)):
        g = cls([380.,358.,57.],timing=[],enabled=False)
        for i in range(9):
            observe(g,i)
        for i in range(9,9+count):
            t = .048*i
            g.timing.append([t,t+.002])
            g.observe(t,[380.+side*12,244.+20*(i-9),13.],[310.,110.+35*(i-9),20.],[380.,358.])
        observe(g,9+count,320.,164.)
        assert g.released==expected
        if not expected:
            assert g.vetoes[-1][1]=="track switch" and g.rest is None
