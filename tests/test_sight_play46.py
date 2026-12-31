"""CL2046. Check public replay, free-drop timing, mechanics and complete coverage."""
import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.continual import sight_play46 as study, sight_play46_report as report
from scripts.continual import sight_play46_diagnose as mechanism


@pytest.fixture(scope="module")
def first():
    rows,events,_,_ = report.load(0)
    return rows,events


def test_inputs_and_unconditional_policy():
    assert study.inputs()==study.LOCK.read_text()
    actor = study.live.prior.player("curve")
    agent = study.session(actor,study.Compare("learned"))
    assert agent.signal.tolist()==[0.] and not agent.orientation.present and agent.empty is None
    np.testing.assert_array_equal(agent.params,study.acquired.screen.models()["unconditional"])
    with pytest.raises(ValueError):
        study.Compare("suspension")


def test_frozen_keeps_within_offer_feedback(first):
    rows,events = first
    assert events["frozen"][0]["at"] is None
    assert rows["learned"][0]["command"]==rows["frozen"][0]["command"]
    assert all(r["before"]==r["after"]==rows["learned"][0]["before"] for r in rows["frozen"])
    assert any(r["before"]!=r["after"] for r in rows["learned"])


def test_first_observation_change_needs_identical_exposures(first):
    rows,events = first
    a,b = rows["learned"][0],rows["paired"][0]
    d = events["paired"][0]
    assert d["at"] is not None and d["rounded"]>d["at"] and d["image"]>d["at"]
    assert a["vision"][d["at"]]["learned"] and not a["vision"][d["at"]]["evidence"]["paired"]
    damaged = deepcopy(a)
    damaged["vision"][d["at"]]["hashes"] = "different pixels"
    with pytest.raises(AssertionError):
        report.branch(damaged,b)


def test_reissue_requires_the_same_completed_marks_and_readout(first):
    row = first[0]["learned"][0]
    for fault in ("future","score","feedback","changed_command"):
        r = deepcopy(row)
        if fault=="future":
            r["log"][0][3][0]["processed"] = 1.
        elif fault=="score":
            r["vision"][r["start"]]["score"] = -200.
        elif fault=="feedback":
            r["log"][0][1][1] += .003
        else:
            r["command"][r["start"]][2] += 1
        with pytest.raises(AssertionError):
            report.reissue(r,study.live.prior.player("curve"),"learned")


def test_re_render_free_drop_matches_all_sixty_packet_hashes(first):
    import cv2
    cv2.setNumThreads(1)
    _,_,p,law = study.setup.body(0)
    row = study.trial(p[0],law,0,0,study.live.prior.player("curve"),"learned")
    reference = first[0]["learned"][0]
    for key in ("vision","command","observed_pitch","hits","clearance"):
        assert row[key]==reference[key]


def test_second_contact_height_and_time_are_separate(first):
    _,_,p,law = study.setup.body(0)
    row = first[0]["frozen"][-1]
    out = mechanism.trace(p[-1],law,row)
    second = out["contacts"][1]
    assert second["lift_mm_s"]>50. and second["rise_mm"]>=45.>second["common_mm"]
    assert out["label"]=="second_clearance"
    assert row["power"]>0 and row["combined"]==0


def test_denominators_and_measured_outcomes():
    result = json.loads((study.ROOT/"summary.json").read_text())
    mechanisms = json.loads((study.ROOT/"mechanism.json").read_text())
    total = study.N*study.M
    assert total==60 and len(mechanisms["games"])==total
    assert result["reissued"]==60*total*len(study.ROLES)
    for k in study.ROLES:
        data = result["phases"]["all"][k]
        assert data["n"]==total
        assert sum(result["phases"][t][k]["n"] for t in
                   ("earlier","same","delayed","missed","rescued","neither"))==total
        assert sum(mechanisms["all"]["tally"][k].values())==total
        assert data["combined"][2]==mechanisms["all"]["tally"][k].get("pair",0)
        changes = mechanisms["timing"]["own"]["counts"][k]
        assert changes==data["timing"]["observed_pitch"]["strictly_before"]<=data["active"]
        assert mechanisms["timing"]["still"]["counts"][k]<=data["active"]
        if k!="learned":
            events = result["events"][k]
            assert len(events)==total and all(r["checked"]>0 for r in events)
