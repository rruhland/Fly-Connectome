import numpy as np

from scripts.experimental import tt181_encoder_impact as study


def test_native_first_available_clock_never_precedes_physical_contact():
    assert study.native_clock({"time": 92/60+1e-14}) == 92
    assert study.native_clock({"time": 92/60+1e-5}) == 93
    assert study.native_clock({"time": 92/60-1e-5}) == 92


def test_encoder_prediction_uses_past_commands_not_current_measurement():
    q = np.reshape(np.arange(50), (10, 5))/100
    ref = np.zeros_like(q)
    u = np.zeros_like(q)
    features, targets = study.body_design(q, ref, u)
    q[6] += study.QUANTUM
    u[6] += .4
    new_features, new_targets = study.body_design(q, ref, u)
    np.testing.assert_array_equal(features[2], new_features[2])
    np.testing.assert_allclose(new_targets[2] - targets[2], study.QUANTUM)
    assert np.any(features[3] != new_features[3])


def test_gap_label_is_not_available_before_the_outbound_frames():
    n = 31
    f = np.arange(n)
    y = -1.51 + .027*abs(f-16)
    p = np.c_[np.zeros(n), y, np.ones(n)]
    p[13:22] = np.nan
    valid = np.isfinite(p).all(axis=1)
    assert not study.gap_teachers(p[:24], valid[:24])
    hit, = study.gap_teachers(p, valid)
    assert abs(hit["start_frame"]-16) < 1e-8
    assert hit["available_frame"] == 24


def test_held_receipts_leave_zero_native_trials_and_no_passed_gate():
    p = study.read(study.PLAN)
    assigned = [i for fold in p["folds"] for i in fold]
    assert len(assigned) == len(set(assigned)) == 32
    for suffix in ("", "-gap"):
        x = study.read(study.ROOT/f"results{suffix}.json")
        assert x["plan"] == study.digest(study.PLAN)
        assert x["native_ticks_executed"] == 0
        assert x["all_actual_controls"] == 33552
        assert x["approaches"]["touched_miss"] == 22
        assert x["gate"] == dict(miss=False, speed=False, direction=False)
        records = study.read(study.ROOT/f"receipts{suffix}.json.gz")
        for detections in records["detections"].values():
            assert sorted(z["id"] for z in detections) == sorted(assigned * 2)
            assert all(t["tick"] is None or t["tick"] >= t["first_observable"]
                       for row in detections for t in row["positives"])
    x = study.read(study.ROOT/"results-gap.json")
    a,b = (x["detection"][k] for k in ("visual:vision", "visual:vision+12bit"))
    assert a["misses_found"] == b["misses_found"] == 14
    assert (a["untouched_fooled_at_near_depth"], b["untouched_fooled_at_near_depth"]) == (12,14)
    assert x["public_vs_combined_latency"]["median_ticks_earlier"] == 0.
