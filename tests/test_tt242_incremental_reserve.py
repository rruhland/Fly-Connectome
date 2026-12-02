from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt242_incremental_reserve as tt
from scripts.experimental.tt4_transfer_trial import _read


def body(bank, *, live=True, target=None):
    home = np.zeros(6)
    actor = SimpleNamespace(step=lambda *a: home)
    box = (None, None, None, (np.ones(6), -np.ones(6), np.ones(6)), home, None, actor, 0)
    return tt.Player(box, bank, np.full(5, .2) if target is None else target, live)


def passage(p, start):
    stock = np.r_[np.zeros(5), .37]
    q = np.zeros(6)
    p.tap.value = np.array([0., .58, 1.])
    p.command(start, None, q, q, stock)
    p.tap.value = np.array([0., .72, 1.])
    return stock, p.command(start + 2, None, q, q, stock)


def test_no_opening_launch_credit_and_separate_next_outbound_before_previous_reward():
    b = tt.Bank()
    p = body(b)
    passage(p, 12)
    p.feedback("legal_return", 1, 20)
    assert not b.rows and 0 in p.pending
    p.feedback("legal_return", -1, 32)
    assert p.pending[0]["offer_tick"] == 32
    passage(p, 72)
    assert set(p.pending) == {0, 1}
    p.feedback("legal_return", 1, 75)
    assert len(b.rows) == 1 and b.rows[0]["paid"] is True and set(p.pending) == {1}
    p.feedback("legal_return", -1, 100)
    p.feedback("point", None, 132)
    assert len(b.rows) == 2 and b.rows[1]["paid"] is False and not p.pending


def test_unoffered_balls_are_censored_and_held_feedback_is_frozen():
    b = tt.Bank()
    p = body(b)
    passage(p, 12)
    p.feedback("point", None, 110)
    assert not b.rows and p.rows[0]["paid"] is None
    before = b.snapshot()
    p = body(b, live=False)
    passage(p, 12)
    p.feedback("legal_return", -1, 48)
    p.feedback("legal_return", 1, 108)
    assert p.rows[0]["paid"] is True and b.snapshot() == before


def test_reserve_uses_bounded_duration_and_preserves_stock_gripper():
    b = tt.Bank()
    b.select = lambda context, live: (1, .5, 1, [3., 3.], [.5, .8])
    p = body(b)
    stock, action = passage(p, 12)
    assert np.allclose(action[:5], p.target) and action[5] == stock[5]
    p.tap.value = None
    for i in range(15,14 + tt.MAX_AGE):
        assert np.allclose(p.command(i, None, np.zeros(6), np.zeros(6), stock), action)
    result = p.command(14 + tt.MAX_AGE, None, np.zeros(6), np.zeros(6), stock)
    assert result is stock
    assert p.rows[0]["issued"] == tt.MAX_AGE


def test_same_public_context_can_change_choice_only_after_paid_and_missed_labels():
    b = tt.Bank()
    here = [0.] * len(tt.SCALE)
    assert b.select(here, False)[0] == 0
    for _ in range(4):
        for arm in (0, 1):
            b.learn(dict(context=here, arm=arm, probability=.5), bool(arm))
    assert b.select(here, False)[0] == 1
    assert b.select([4.] * len(tt.SCALE), False)[0] == 0
    restored = tt.Bank(b.snapshot())
    assert restored.select(here, True) == b.select(here, True)


def test_sealed_independent_legacy_draws_and_unchanged_assignment_after_clock_fix():
    p = _read(tt.PLAN)
    before = _read(tt.ROOT / "preflight-protocol.json")
    cards = p["practice"] + p["assessment"]
    assert len({c["id"] for c in cards}) == tt.N+tt.H
    assert p["practice"] == before["practice"] and p["assessment"] == before["assessment"]
    assert len({c[k] for c in cards for k in ("seed","reply_seed")}) == 2*len(cards)
    assert p["training_cap"] == 240 and all(c["profile"] == "reach" for c in cards)


def test_same_microtime_final_separation_does_not_erase_natural_point():
    old = _read(tt.ROOT / "terminal-preflight.json.gz")["row"]
    assert old["events"][-1]["kind"] == "separation"
    assert tt.terminal_event(old["events"]) == old["events"][-2]
    assert tt.terminal_event(old["events"])["step"] == len(old["actions"])


def test_held_result_keeps_typical_games_distinct_from_total_and_exact_arrivals():
    d = _read(tt.REPORT)
    assert d["practice_complete"] and d["held_complete"]
    assert d["paired"]["sum"] == 5 and d["paired"]["mean_interval"][0] < 0
    assert [d["held"][k]["median"] for k in ("ordinary", "learned")] == [5, 4]
    assert [d["held"][k]["thresholds"]["5"] for k in ("ordinary", "learned")] == [6, 5]
    assert not d["matched"]["flips"] and d["matched"]["shared"]["opening/1_to_1"] == 9
    q = _read(tt.EXAM)
    assert tt.matched_changes(q["rows"]) == d["matched"]


def test_completed_native_witnesses_replay_both_arms_on_largest_score_changes():
    d = _read(tt.WITNESS)
    assert d["practice"] == tt.N and d["held"] == tt.H
    assert {(x["id"], x["group"]) for x in d["proofs"] if x["group"] != "practice"} == {
        (11886, "ordinary"), (11886, "learned"), (13976, "ordinary"), (13976, "learned")
    }
    assert sum(x["proof"]["clearance"]["samples"] for x in d["proofs"]) == 49330
    assert all(x["proof"]["launches"] == 1 and not x["proof"]["clearance"]["penetration_samples"]
               for x in d["proofs"])
