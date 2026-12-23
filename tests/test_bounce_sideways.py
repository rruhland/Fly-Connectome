"""Offline causal rebound steering, observation replay, and response carry."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.sideways_score import Comparison
from scripts.bouncing.sideways_audit import verify
from scripts.continual.bounce_sideways import Sideways, correction, first_reading, report


def drop():
    record = dict(active=.40,table_outlines=[],samples=[],marks=[],exchanges=[])
    heights = [120]*9+[140,180,240,302,246,203,198,211,241,295,230]
    for i,y in enumerate(heights):
        t = .04*i
        x = 320.+4.*max(i-12,0)
        pitch = -.019*min(max(0,i-11),5)
        n = np.array([pitch,-np.sqrt(1.-pitch**2-.28**2),-.28])
        shape = 76**2*(np.eye(2)-np.outer(n[:2],n[:2]))
        record["marks"].append([[320.,240.],[x,y,20.],None])
        record["samples"].append(dict(stamp=t,sampled=t))
        record["table_outlines"].append([t,shape.tolist()])
        # Attribute observed change to roll with one frame of delay.
        q = [0.,0.,0.,0.,-.019*min(max(0,i-10),5)]
        record["exchanges"].append(dict(sampled=t,q=q))
    return record


def test_prefix_replay_abstains_until_supported_and_ignores_later_changes():
    record = drop()
    initial = json.dumps(record)
    summary = report(record)
    assert json.dumps(record)==initial
    assert summary["after_release_cue_ms"]==160
    assert summary["roll_target_deg"]==pytest.approx(-3.78,abs=.01)
    assert summary["across_mm_s"]==100
    assert summary["pitch_roll"][1]>.99
    for i in range(15,len(record["marks"])):
        record["marks"][i][1] = None
        record["exchanges"][i]["q"] = [1.]*5
    assert report(record)==summary
    record["exchanges"] = record["exchanges"][:14]
    assert report(record) is None
    assert first_reading({"active":None}) is None
    assert first_reading({"active":.4}) is None


def test_missing_feedback_or_late_samples_cannot_steer():
    record = drop()
    for row in record["exchanges"]:
        row["q"] = [0.]*5
    assert report(record) is None
    record = drop()
    for row in record["samples"]:
        row["sampled"] += .20
    assert report(record) is None


def test_fork_controls_share_only_prior_history_and_use_normal_equilibrium():
    panel = Comparison("fork")
    assert "inverted" in panel.roles and "reverse" not in panel.roles
    history = dict.fromkeys(panel.roles,None)
    weights = dict.fromkeys(panel.roles,0.)
    history["prior"] = object()
    weights["prior"] = .7
    panel.previous["prior"] = np.array([.1,.5])
    panel.previous["relative"] = np.array([.2,.3])
    panel.history(history,weights)
    for k in panel.roles:
        assert history[k] is history["prior"] and weights[k]==.7
        np.testing.assert_array_equal(panel.previous[k],[.1,.5])


def test_audit_rejects_unmatched_control_even_if_summary_scores_tie():
    row = {}
    for k,mode in (("prior","roll"),("relative","roll"),("inverted","reverse"),("neutral","neutral")):
        cue = first_reading(drop(),mode)
        row[k] = dict(lead=4.,carried=True,weight=.5,at=0,targets=[],shadow=cue,steer=cue)
    assert verify(row)==60
    row["inverted"]["targets"] = [[20,0,0,0,0,1]]
    with pytest.raises(ValueError,match="before roll"):
        verify(row)
    row["inverted"]["targets"] = []
    row["relative"]["carried"] = False
    with pytest.raises(ValueError,match="history"):
        verify(row)


def test_preserve_window_across_attempts_except_explicit_reset():
    panel = Comparison("controls")
    bank = np.array([[1.,0.],[0.,1.]])
    trial = SimpleNamespace(window=SimpleNamespace(samples=4,export=lambda:bank),
                            pitch_projection=None,carried=False)
    for k in ("relative","fresh","legacy"):
        panel.setups[k] = SimpleNamespace(offset=np.zeros(2))
        panel.impacts[k] = []
        panel.outcome(trial,k,{})
    assert set(panel.previous)=={"relative"}
    trial.window.samples = 0
    trial.window.export = lambda:None
    panel.outcome(trial,"relative",{})
    assert panel.previous["relative"] is bank


def test_action_stays_on_roll_and_only_after_visible_rebound():
    data = drop()
    now = .4
    before = np.array([.1,.1,.1,.1,.1])
    samples,marks,enc = [],[],[]
    policy = Sideways(lambda a,*args:a,samples,marks,dict(data["table_outlines"]),
                      enc,lambda:now,"roll")
    def choose():
        return policy(before,np.zeros(5),np.full(5,.02),0.)
    assert choose() is before
    for s,m,q in zip(data["samples"],data["marks"],data["exchanges"]):
        now = s["sampled"]
        samples.append(s)
        marks.append(m)
        if now>.4:
            action = choose()
            if now<.56:
                assert action is before
            else:
                assert -.72<=action[4]<0.
                np.testing.assert_array_equal(action[:4],before[:4])
        enc.append(q)
    assert policy.reading==first_reading(data)
    obs = policy.reading
    np.testing.assert_allclose(correction(obs,"reverse"),-correction(obs,"roll"))
    assert not correction(obs,"neutral").any()
    now = 1.04
    assert choose() is before
