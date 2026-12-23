"""Reduced desk exposures, with no actuator or simulator dependencies."""
import pytest

from scripts.continual.bounce_rebound8 import Rebound8


def expose(view,ms,y,*,x=378,fy=345,wrist=None,wt=None):
    t = ms*.001
    marks = (None if fy is None else [378,fy],None if y is None else [x,y,13],wrist)
    timing = None if wt is None else [wt*.001,wt*.001+.001]
    point = None if y is None else [0.,0.,(345-y)*.0015]
    view.observe(t,marks,13.,58.,point,timing)
    return view.phase(t+.035)


def blank_trough():
    view = Rebound8()
    assert expose(view,38,216) is None
    assert expose(view,87,272) is None
    assert expose(view,134,None,wrist=[325,263,13],wt=140) is None
    return view


def test_first_clip_blurred_trough_and_wrist_slowdown():
    view = blank_trough()
    assert expose(view,182,272,fy=332,x=385,wrist=[315,220,23],wt=188)=="rise"
    assert expose(view,246,251,fy=None,x=395,wrist=[309,214,24],wt=236)=="apex"
    assert expose(view,294,246,fy=320,x=404,wrist=[309,214,24],wt=236)=="apex"
    assert expose(view,342,258,fy=323,x=411,wrist=[314,243,15],wt=348)=="return"
    assert view.phase(.411) is None
    assert expose(view,390,291,fy=325,x=417) is None  # drifting over the tip
    assert [p for _,p in view.events]==["rise","apex","return"]
    view.clear()
    assert view.phase(.39) is None and len(view.events)==3


@pytest.mark.parametrize("wt,wrist",[
    (140,[315,220,23]),(228,[315,220,23]),(188,[315,270,23]),
    (188,[415,220,23]),(188,None)])
def test_blank_needs_independent_upward_wrist_evidence(wt,wrist):
    assert expose(blank_trough(),182,272,fy=332,x=385,wrist=wrist,wt=wt) is None


def test_thirty_fps_blank_cannot_count_as_a_contiguous_table_pair():
    view = Rebound8()
    expose(view,0,260)
    expose(view,33,315)
    expose(view,66,None,wrist=[325,263,13],wt=72)
    assert expose(view,99,280,wrist=[325,263,13],wt=72) is None


def test_second_clip_slowdown_before_downward_table_frame():
    view = Rebound8()
    assert expose(view,38,247) is None
    assert expose(view,86,316,wrist=[333,269,18],wt=92) is None
    assert expose(view,134,290,fy=342,wrist=[325,225,21],wt=140)=="rise"
    assert expose(view,182,267,fy=336,wrist=[317,211,26],wt=188)=="apex"
    assert view.phase(.199)=="apex"
    assert expose(view,230,263,fy=331,wrist=[317,222,21],wt=236)=="apex"
    assert expose(view,278,277,fy=332,wrist=[322,249,16],wt=284)=="return"
    assert expose(view,342,314,fy=338,wrist=[328,293,14],wt=348) is None


def test_table_only_repeating_visible_flights():
    view = Rebound8()
    for i,y in enumerate((250,320,285,278,299,320,285,278,299)):
        expose(view,50*i,y)
    assert [p for _,p in view.events]==["rise","apex","return"]*2
    assert expose(view,450,None) is None
    assert expose(view,500,280) is None


def test_no_separation_no_trigger_or_continuation_across_a_pause():
    view = Rebound8()
    for i,fy in enumerate((345,345,325,321)):
        assert expose(view,i*50,250 if not i else fy-25,fy=fy) is None
    assert not view.events
    assert expose(view,200,325) is None
    assert expose(view,250,285)=="rise"
    view.clear()
    assert view.phase(.27) is None
    assert expose(view,300,283) is None
    assert expose(view,350,299) is None


def test_no_turn_after_duplicate_or_stale_observation():
    for t in (100,205):
        view = Rebound8()
        for i,y in enumerate((250,320,285)):
            expose(view,i*50,y)
        assert view.phase(.12)=="rise"
        assert expose(view,t,283) is None
        assert expose(view,t+50,299) is None
