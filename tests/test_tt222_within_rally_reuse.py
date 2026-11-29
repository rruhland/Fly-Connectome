"""Archive-only checks that require no new TT216 physical points."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.experimental import tt222_within_rally_reuse as t

TT212 = Path("artifacts/tt212_shared_prefix")


def test_primary_and_reserved_are_exact_preassigned_positions():
    d, s = t.schedule()
    for stage, begin in (("primary", 72), ("reserved", 144)):
        assert [r["position"] for r in d[stage]["points"]] == list(range(begin+1, begin+13))
        assert [r["card"] for r in d[stage]["points"]] == s["practice"][begin:begin+12]


def test_real_equal_pairs_have_same_offers_and_no_fork():
    d = t._read(TT212 / "identical.json.gz")
    proof = d["modes"]["paired"]
    facts = t.relationships(*proof["rows"], d["card"], proof["counters"])
    assert facts["first_fork_tick"] is None
    assert facts["active_paid_before_fork"] is None
    assert facts["active_own"] == facts["frozen_own"] == 11
    assert len(facts["common_offers"]) == facts["common_offer_prefix"] == facts["active_offers"]
    assert all(q["active_paid"] == q["frozen_paid"] for q in facts["common_offers"])


def test_existing_divergent_proof_cannot_be_called_within_point_learning():
    d = t._read(TT212 / "divergent.json.gz")
    proof = d["modes"]["paired"]
    with pytest.raises(ValueError, match="diverged before their first physically paid update"):
        t.relationships(*proof["rows"], d["card"], proof["counters"])


def test_frozen_callbacks_do_not_write():
    learned = []
    misses = []
    a = SimpleNamespace(priors=SimpleNamespace(keep=lambda x, y: learned.append(y)),
                        missed=lambda x: misses.append(x))
    with t.frozen_stores(a):
        assert a.priors.keep([], ("live", 101, 1)) == 0
        a.missed("unpaid")
    assert not learned and not misses
    a.priors.keep([], ("live", 101, 1))
    a.missed("unpaid")
    assert learned and misses
