from itertools import product

import numpy as np

from scripts.continual import credit_randomization as audit


def event(n, x=0):
    return dict(context=[x]*16, visible={"landing": n, "join": 4})


def test_convolution_preserves_duplicate_histories_and_ties():
    dist = audit.distribution([[1, 1, 2], [3, 4]], 5)
    assert dist["histogram"] == {4: 2, 5: 3, 6: 1}
    assert dist["tail"] == 4/6
    assert dist["mean"] == 29/6


def test_only_chosen_observation_and_only_after_choice():
    class ReadOnce:
        def __init__(self, expected):
            self.expected = expected

        def __getitem__(self, key):
            assert key == self.expected
            self.expected = None
            return 0

    h = [dict(context=[0]*16, visible=ReadOnce(a))
         for a in ["landing", "join"]]
    h.append(dict(context=None, visible={}))
    assert audit.replay([], h)[0] == ["landing", "join", "landing"]
    assert h[0]["visible"].expected is None and h[1]["visible"].expected is None
    assert audit.replay([], [event(0), event(0)], mask=1)[0] == ["landing", "landing"]


def test_missing_observations_and_history_reset():
    h = [event(None), event(0), event(0), event(0)]
    assert audit.run([], h+h) == ["landing", "landing", "join", "join"]*2
    assert audit.run([], h+h, frozen=True) == ["landing"]*8


def test_omission_holds_other_action_labels_fixed():
    h = [event(0), event(0, .1), event(0, .2)]
    _, trace = audit.replay([], h, trace=True)
    last = trace[-1]["past"]
    assert [p["action"] for p in last] == ["landing", "join"]
    for j, e in enumerate(reversed(h[:2])):
        a = last[1-j]["action"]
        m = audit.policy.Memory([(e["context"], a, e["visible"][a])], role="ready")
        assert np.isclose(last[j]["without"], np.diff(m.predict(h[-1]["context"]))[0])


def test_exhaustive_credit_matches_two_history_cartesian_product():
    h = [dict(event(0), landing=dict(n=1), join=dict(n=2)) for _ in range(4)]
    scores = [sum(audit.powers(h, audit.replay([], h, mask=i)[0])) for i in range(8)]
    dist = audit.random_credit([], h+h, 6)["total"]
    assert dist["assignments"] == 64
    assert dist["histogram"] == audit.Counter(a+b for a, b in product(scores, repeat=2))


def test_placement_excludes_no_entry_and_preserves_slot():
    rows = [dict(panel="varied", i=i, entry=5 if i < 8 else None, landing=dict(n=1), join=dict(n=n))
            for i, n in [(0, 4), (4, 6), (8, 1), (1, 3)]]
    d = audit.placement(rows, ["landing", "join", "landing", "join"])
    assert d["sizes"][0]["eligible"] == 2
    assert d["total"]["histogram"] == {9: 1, 11: 1}


def test_pinned_ready_and_full_reproduction():
    orig, test = audit.read()
    practice = audit.practice(orig)
    assert len(practice) == 44
    for width, key in [(6, "ready"), (16, "online")]:
        assert audit.run(practice, test, width=width) == [r["choice"][key] for r in test]


def test_neutral_changes_value_but_preserves_missingness():
    h = [event(None), event(0), event(0)]
    acts, trace = audit.replay([], h, trace=True, neutral=True)
    assert acts == ["landing"]*3
    assert trace[1]["past"] == []
    assert trace[2]["past"] == [dict(index=1, action="landing", count=2, without=0.)]


def test_practice_label_flip_by_history_without_replacing_values():
    rows = [dict(event(0), i=5), dict(event(3), i=6)]
    data = audit.practice(rows, flip=2)
    assert [a[1:] for a in data] == [("landing", 0), ("join", 4), ("join", 3), ("landing", 4)]
    assert audit.practice(rows, flip=2, omit=0) == data[2:]
