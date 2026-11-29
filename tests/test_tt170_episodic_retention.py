from scripts.experimental import tt170_episodic_retention as study


def test_paid_lifetime_reconstructs_exact_natural_eviction():
    d = study._read(study.AUDIT)
    assert d["first_absent_point_boundary"] == 26
    assert [(b["appends"], b["lesson"]) for b in d["blocks"]] == [
        (255, 29), (397, 29), (361, 0), (124, 0)
    ]
    rows = d["rows"]
    assert len(rows) == 48 and all(r["lesson_after"] == 29 for r in rows[:24])
    assert all(not r["lesson_before"] for r in rows[26:])
    p = d["displacement_pulses"]
    assert [(z["index"], z["own_reward"], z["lesson_after"]) for z in p] == [
        (25, 21, 26), (26, 1, 21), (26, 2, 17), (26, 3, 13),
        (26, 4, 9), (26, 5, 5), (26, 6, 1), (26, 7, 0),
    ]
    assert len({i["sha"] for z in p for i in z["disappeared"]}) == 29
    assert all(rows[z["index"] - 1]["first_control_change_vs_no_lesson"] < z["tick"] for z in p)


def test_recall_reserves_exactly_29_without_suppressing_new_credit():
    q = study.Durable(maxlen=study.CAPACITY)
    q.extend(range(768))
    q.extend(range(768, 768+71))
    assert len(q) == 768
    assert list(q) == list(range(29)) + list(range(100, 839))
    q.extend(range(839, 1639))
    assert list(q) == list(range(29)) + list(range(900, 1639))


def test_three_arms_share_same_739_recent_actual_movements():
    p = study._read(study.PLAN)
    assert p["serial"] == 420 and p["boundary"] == 26
    assert len({c["id"] for c in p["practice"]}) == 8
    assert not set(p["exclusions"]) & {c["id"] for c in p["practice"]}
    banks = {}
    for name in study.ARMS:
        path = study.ROOT / f"{name}-initial.json"
        assert p["arms"][name]["weights"] == study._hash(study.factor.weights(path))
        banks[name] = study.factor.load_rows(path)
        assert len(banks[name]) == 768
    first = next(iter(banks["ordinary"]))[2]
    assert first[0] != "live" or first[1] != 394
    for name, serial in [("practice", 394), ("older", 369)]:
        rows = banks[name]
        assert {(t[0], t[1]) for _, _, t in rows[:29]} == {("live", serial)}
        assert {t[2] for _, _, t in rows[:29]} == set(range(1, 8))
        assert all(study.factor.identical(x, y) for x, y in zip(rows[29:], banks["ordinary"][29:], strict=True))
    initial = study._read(study.ROOT/"ordinary-initial.json")["rows"][0]["memory"]["after"]
    assert study._read(study.AUDIT)["rows"][25]["after_digest"] == initial
