from copy import deepcopy

import numpy as np

from scripts.continual.bounce_response import kinematics, match


def synthetic():
    rows = []
    previous = np.zeros(5)
    for t in range(72):
        start = t/30
        target = np.zeros(5)
        target[3] = .004*(10-abs((t+10)%40-20))
        rows.append(dict(start=start,sampled=start,before_write=start,ack=start,
                         q=previous.tolist(),ref=previous.tolist(),issued=target.tolist(),late=False))
        previous = target
    return dict(axis="wrist_flex",exchanges=rows)


def test_future_feedback_cannot_change_selection():
    data = synthetic()
    result = match(data)
    assert result["status"] == "responsive"
    assert result["test_pairs"] == 22
    changed = deepcopy(data)
    for row in changed["exchanges"][-20:]:
        row["q"][3] += .01
    later = match(changed)
    assert result["early_mae_deg"] == later["early_mae_deg"]
    assert result["test_mae_deg"] != later["test_mae_deg"]


def test_ambiguous_motion_and_invalid_history():
    data = synthetic()
    for row in data["exchanges"]:
        row["q"] = [0.]*5
    assert match(data)["status"] == "unresolved"
    data["exchanges"][44]["ref"][2] += .01
    assert match(data)["status"] == "discontinuity"
    data["exchanges"][-1]["late"] = True
    assert match(data)["status"] == "incomplete"


def test_achieved_acceleration_uses_measured_times_and_skips_gaps():
    t = np.cumsum([.033,.031,.035,.032,.034,.033,.11,.033,.033,.033,.033])
    rows = [dict(sampled=s, q=[np.deg2rad(6+10*s-120*s*s)]) for s in t]
    stats = kinematics(rows,0)
    assert stats["windows"] == 3
    assert stats["abs_accel_deg_s2_p95"] == 240
    assert kinematics(rows[:4],0) is None
