"""Retain the actual counterfactual, uninterrupted replay, and disjoint transfer ledger."""
import numpy as np

from scripts.experimental import tt437_terminal_learning as study
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_each_stored_repair_preserves_the_earned_prefix():
    course = _read(study.ROOT/"practice.json")
    parent = _read(study.START/"held-trained.json.gz")["rows"][0]
    accepted = 0
    for lesson in course["history"]:
        baseline = lesson["trials"][0]
        assert not baseline["value"][0] and baseline["point"]
        if lesson["added"]:
            accepted += 1
            child = _read(study.ROOT/f"learned-{accepted}.json.gz")
            tick = lesson["cue_tick"]
            assert np.array_equal(parent["actions"][:tick], child["actions"][:tick])
            leg = lesson["leg"]
            delivered = child["placements"]["delivered"]
            assert study.course.C.mixed.h.arrival(child["events"], delivered[leg]) == lesson["incoming"]
            assert delivered[leg]["near_landed"] and delivered[leg+1]["far_contact"]
            assert child["point"] and child["own"] == lesson["after"]["own"]
            parent = child
    assert _read(study.ROOT/"model.json")["lessons"] == course["lessons"]
    witness = _read(study.ROOT/"witness.json")
    assert witness["source"] == _hash(study.ROOT/f"learned-{accepted}.json.gz")
    assert witness["movie"] == _hash(study.ROOT/"practice-rally.mp4")
    assert witness["own"] == parent["own"] and witness["clearance"]["penetration_samples"] == 0


def test_fresh_panel_pairs_all_actual_openings_and_every_natural_ending():
    spec = _read(study.ROOT/"protocol.json")
    ids = [c["id"] for c in spec["validation"]["assessment"]]
    assert len(set(ids)) == 12 and spec["source"] not in ids
    records = [_read(study.ROOT/f"panel-{role}.json.gz") for role in ("original","seed","learned")]
    for series in records:
        assert [r["id"] for r in series] == ids
        assert all(r["point"] and r["events"][-1]["kind"]=="point" for r in series)
    for before, seed, after in zip(*records,strict=True):
        assert before["opening"] == seed["opening"] == after["opening"]
        if not after["used"]:
            assert after["actions"] == seed["actions"]


def test_confirmation_has_unique_starts_across_other_live_courses():
    from scripts.experimental import tt437_transfer_confirmation as confirm
    spec = confirm.enrollment()
    panels = [x["assessment"] for x in spec["decks"].values()]
    first = _read(study.ROOT/"protocol.json")["validation"]["assessment"]
    other = [_read(study.ROOT.parent/"tt435_sequential_effects"/f"{stage}-plan.json")["assessment"]
             for stage in ("held","course")]
    cards = [c for p in [*panels,first,*other] for c in p]
    assert len(set(c["id"] for c in cards)) == len(cards)
    assert len(set(c[k] for c in cards for k in ("seed","reply_seed"))) == 2*len(cards)
