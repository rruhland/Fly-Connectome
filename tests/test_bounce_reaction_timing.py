"""Synthetic public marks for the offline repeat-cue timing comparison."""

from scripts.bouncing.reaction_timing_audit import next_low, summarize, timing


def recording(return_index=6):
    active = 10.
    gaps = [160, 160, 87, 15, 31, 45, 23, 6, 14]
    stamps = [-200, -100, -10, 40, 90, 140, 190, 240, 290]
    samples = [dict(stamp=active + ms / 1000, sampled=active + (ms+22) / 1000)
               for ms in stamps]
    marks = [((100, 200), (100, 200 - 26 - gap, 20), None) for gap in gaps]
    summary = dict(motion=dict(response_ms=[None, None, None, 100]),
                   rise_feedback=[[samples[return_index]["stamp"], 30, 1.5]])
    return dict(active=active, samples=samples, marks=marks, summary=summary,
                survey=dict(blade=[100, 200, 76]))


def test_compare_host_availability_to_image_low():
    row = timing(recording())
    assert row["next_low_ms"] == 240
    assert row["rise"] == dict(frame_ms=90, host_ms=112, lead_ms=128)
    assert row["return"] == dict(frame_ms=190, host_ms=212, lead_ms=28)


def test_same_frame_is_late_and_missing_events_remain_unmatched():
    late = timing(recording(return_index=7))
    assert late["return"]["lead_ms"] == -22
    for index in (3, 8):  # Previous or following flight cannot replace a missed cue.
        other = timing(recording(return_index=index))
        assert "return" not in other
    result = summarize([late, other, {}])
    assert (result["drops"], result["visible_cycles"], result["matched"]) == (3, 2, 1)
    assert result["return"]["late"] == 1
    assert result["return"]["at_least_initial_response"] == 0
    assert result["rise"]["at_least_initial_response"] == 1


def test_unseen_or_ambiguous_lows_are_not_scored():
    data = recording()
    data["marks"][7] = (None, None, None)
    assert "rise" not in timing(data)
    assert next_low([(10, 30), (60, 10), (160, 25)], 10) is None
    assert next_low([(10, 30), (60, 10), (110, 11), (160, 4), (210, 20)], 10) is None
    assert next_low([(10, 30), (60, 10)], 10) is None
    assert summarize([])["rise"]["lead_ms"] == dict(n=0)
