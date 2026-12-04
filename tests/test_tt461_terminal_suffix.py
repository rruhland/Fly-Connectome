import pytest

from scripts.experimental.tt456_retained_returns import grade


def receipt():
    # 7833 ended in the own half while the ball also cleared the net geometry.
    return {
        "events": [dict(kind="legal_return",side=1),
                   dict(kind="legal_return",side=-1),
                   dict(kind="legal_return",side=1),
                   dict(kind="legal_return",side=-1),
                   dict(kind="point",winner=-1,reason="own_half",step=230,time=3.831249999999942)],
        "placements":{"delivered":[dict(near_landed=True),dict(near_landed=False)]},
    }


def test_same_time_net_separation_does_not_change_real_point_credit():
    row = receipt()
    expected = grade(row)
    row["events"].append(dict(kind="separation",collider="net",step=230,time=row["events"][-1]["time"]))
    assert grade(row)==expected==dict(own=1,offers=2,opening=1.,won_on_return=False,powered=1)
    assert row["events"][-1]["kind"]=="separation"


@pytest.mark.parametrize("suffix",[
    dict(kind="legal_return",side=1,time=3.831249999999942),
    dict(kind="point",winner=1,time=3.831249999999942),
    dict(kind="separation",collider="net",time=3.833333333333275),
])
def test_unexpected_or_later_native_event_cannot_leak_into_score(suffix):
    row = receipt()
    row["events"].append(suffix)
    with pytest.raises(ValueError,match="after a scored point"):
        grade(row)


@pytest.mark.parametrize("terminal",["let","timeout"])
def test_one_point_grade_does_not_count_a_let_or_timeout_as_a_scored_point(terminal):
    row = receipt()
    row["events"][-1]["kind"] = terminal
    with pytest.raises(ValueError,match="Complete native point"):
        grade(row)
