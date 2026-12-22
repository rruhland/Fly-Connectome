import pytest

from scripts.bouncing.retarget_score import cases, evaluate


def action(t, start, target, prev, samples):
    joint = "wrist_flex"
    return dict(action="apply_cartesian", route_checkpoints=2,
                payload=dict(live=True), transitions=["moving"], status="retargeted",
                elapsed_seconds=.15, started_monotonic=t, targets={joint: target},
                previous_targets={joint: prev}, profile={joint: dict(
                    profile_start_raw=start, goal_raw=target, goal_speed_raw=120,
                    acceleration_raw=12, output_limit_raw=200)},
                samples=[dict(health=dict(time_monotonic=t+delay), positions={joint: q})
                         for delay, q in samples])


def example():
    a = action(0., 1250, 1310, 1210, [(.1, 1255)])
    b = action(.15, 1260, 1200, 1310, [(.094, 1268)])
    return a, b


def test_recent_motion_and_shared_measurement():
    batch = list(cases(*example()))
    assert len(batch) == 2
    h, w, t, observed = batch[0]
    assert h == 62.5 and observed == 8
    assert t == pytest.approx(.094)
    assert w.velocity == pytest.approx(100)
    assert w.previous == 1310
    result = evaluate([(False, batch), (True, batch)])
    assert result["actions"]["shared_measurements"] == 2
    assert sum(result["training"].values()) == 1
    assert result["mae_deg"]["125/opposed"]["online"] == result["mae_deg"]["125/opposed"]["frozen"]


def test_no_ambiguous_handoffs():
    a, b = example()
    for change in (dict(route_checkpoints=3), dict(payload=dict(stream_id="x", live=True)),
                   dict(started_monotonic=1), dict(previous_targets={"wrist_flex": 1330})):
        assert not list(cases(a, {**b, **change}))
    b["profile"]["wrist_flex"]["goal_raw"] += 1
    assert not list(cases(a, b))
