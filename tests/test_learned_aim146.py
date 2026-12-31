"""Checks for public evidence, carry and comparisons of learned optical goals."""
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.continual.learned_aim146 import Memory, Flow, reading


def test_cue_is_excluded_and_stale_marks_are_ignored():
    before = [(.000,.03,False),(.025,.01,False)]
    cue = [(.050,.45,True)]
    assert reading(cue+[(.070,.14,True)]) is None
    v = reading(before+cue+[(.070,.14,True),(.112,.16,True),(.2,-.33,True)])
    assert v.before == pytest.approx(.02)
    assert v.after == pytest.approx(.15)
    assert v.count == 2
    with pytest.raises(ValueError):
        reading(cue+cue)
    with pytest.raises(ValueError):
        reading([(0.,np.nan,False)])


def test_confirmation_and_bounded_learning():
    learner = Memory(.01,.05)
    assert learner.propose() == (0,)*3
    assert not learner.receive(None,(0,)*3,(0,)*3)
    with pytest.raises(ValueError):
        learner.receive(Flow(None,.2,3),(0,)*3,(4,)*3)
    assert learner.receive(Flow(None,.2,3),(0,)*3,(0,)*3)
    assert learner.propose() == (-12,)*3
    for _ in range(5):
        assert learner.receive(Flow(None,-.5,3),(0,)*3,learner.propose())
    assert learner.propose() == (16,)*3
    assert len(learner.lessons)==3


def test_first_and_reversed_updates():
    first = Memory(.01,.05,"first")
    reverse = Memory(.01,.05,"reverse")
    missing = Memory(.01,.05,"neutral")
    for h in (first,reverse,missing):
        h.receive(Flow(None,.15,3),(0,)*3,(0,)*3)
    assert first.propose() == (-8,)*3
    assert reverse.propose() == (8,)*3
    assert missing.propose() == (0,)*3
    assert not first.receive(Flow(None,-.3,3),(-6,)*3,first.propose())
    assert first.propose() == (-8,)*3


def test_measured_and_asked_for_differ():
    channels = [Memory(.01,.05,m) for m in ("carry","requested")]
    for h in channels:
        h.receive(Flow(None,.15,3),(0,)*3,(0,)*3)
        h.receive(Flow(None,.05,3),(-2,)*3,h.propose())
    assert channels[0].propose() != channels[1].propose()


def test_unseen_incoming_keeps_real_timestamp():
    from scripts.continual.learned_aim146_exposure import flow
    a = SimpleNamespace(missing_turn=True,active_mark=True,vision=SimpleNamespace(first=[.42,.39]),
                        marks=[(.43,.11,True),(.48,.13,True),(.54,-.31,True)])
    seen = flow(a)
    assert seen.before is None and seen.after == pytest.approx(.12) and seen.count == 2
    a.marks = a.marks[1:]
    assert flow(a) is None


def test_preparation_bounds():
    from scripts.continual.learned_aim146_lab import path
    for target in ((16,-11,3),(-12,-12,-12),(0,0,0)):
        prep,n = path(target)
        u = np.vstack((np.zeros(3),prep[:n]))
        np.testing.assert_array_equal(u[-1],target)
        rate = np.diff(u,axis=0)
        assert abs(rate).max() <= 3
        assert abs(np.diff(rate,axis=0,prepend=np.zeros((1,3)))).max() <= 2


def test_privileged_gates_cannot_fabricate_a_measurement():
    from scripts.continual.learned_aim146_change import lesson
    evidence = Flow(None,-.1,2)
    assert lesson(evidence,"success",True) == evidence
    assert lesson(evidence,"failure",True) is None
    assert lesson(evidence,"failure",False) == evidence
    assert lesson(None,"success",True) is None


def test_practice_and_pilot_reproduce():
    import json
    from scripts.continual import learned_aim146_panel as panel, learned_aim146_train as train
    with np.load(train.PRACTICE,allow_pickle=False) as a:
        fits = json.loads(train.FIT.read_bytes())["results"]
        assert {k:train.fit(a[k]) for k in a.files} == fits
    with np.load(panel.TAPE,allow_pickle=False) as a:
        summary = json.loads(panel.REPORT.read_bytes())["results"]
        assert {k:panel.results(a[k]) for k in a.files} == summary
        assert all(d["advance"] for d in summary.values())


def test_archive_checks_receipt_before_changing_context():
    from scripts.continual.learned_aim146_recall import Archive
    recalled = Archive(.01,.05,.02)
    cleared = Archive(.01,.05,.02,clear=True)
    for h in (recalled,cleared):
        h.receive(Flow(None,.15,3),(0,)*3,(0,)*3)
        assert h.propose() == (-8,)*3
        with pytest.raises(ValueError):
            h.receive(Flow(None,-.20,3),(-8,)*3,(0,)*3)
        assert len(h.records)==1
        h.receive(Flow(None,-.20,3),(-8,)*3,h.propose())
        assert h.event=="new"
        last = h.propose()
        assert last[0]>0
        h.receive(Flow(None,.15+.01*last[0],3),last,last)
    assert recalled.event=="recalled" and len(recalled.records)==2
    assert cleared.event=="new" and len(cleared.records)==1


def test_retention_contrasts_drop_whole_rooms():
    from scripts.continual.learned_aim146_score import contrast
    x = [[2,2,2],[0,0,2]]
    y = [[0,1,2],[2,0,1]]
    r = contrast(x,y)["2"]
    assert (r["gained"],r["lost"],r["net"],r["omit"],r["omit_drop"])==(3,1,2,0,1)


def test_switch_screen_reproduces():
    import json
    from scripts.continual import learned_aim146_switch as switch
    d = json.loads(switch.OUT.read_bytes())
    with np.load(switch.TAPE,allow_pickle=False) as history:
        for key,a in d["results"].items():
            for part in ("stable","changed"):
                assert switch.summarize(history[key+"_"+part]) == a[part]
            assert switch.decision(a) == a["decision"]
            assert a["decision"]["changes"] and a["decision"]["preserved"]
            assert a["decision"]["retrieval"] < 0


def test_desk_histories_and_reused_subset():
    import json
    from scripts.continual import learned_aim146_score as score
    d = json.loads(score.OUT.read_bytes())
    old = d["results"]["old"]
    assert old["ordinary-pixels"]["carry_matched"]["against_projected"]["1"]["net"] == 0
    assert old["higher-pixels"]["stats"]["carry"]["total"]["count"] == [11,4,0,0,0]
    assert old["higher-pixels"]["changes"]["neutral"]["2"]["omit"] == 0
    assert old["higher-restricted"]["stats"]["carry"]["lessons"] == 8
    assert old["higher"]["stats"]["carry"]["lessons"] == 48
    for k in ("ordinary","higher","tilt"):
        for role in ("carry","neutral"):
            v = old[k]["stats"][role]
            assert v["cut"] == v["total"]
