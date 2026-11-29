import numpy as np

from scripts.experimental import tt211_open_short_scaffold as study


def test_fixed_real_continuation_has_no_practice_cap_or_reassignment():
    p = study._read(study.PLAN)
    archive = study._read(study.full.PLAN)
    source = study._read(study.START)
    assert len(p["practice"]) == 32 and p["practice"] == archive["practice"][:32]
    assert p["probe_indices"] == [0, 8, 16, 24]
    assert source["dose"] == 294 and source["serial"] == p["starting_serial"] == 516
    with np.load(study.weights(study.START)) as f:
        assert int(f["serial"]) == 516 and len(f["tags"]) == 768
    assert p["starting_digest"] == source["rows"][-1]["memory"]["after"]


def test_retained_decks_use_distinct_practice_disjoint_measured_release_ids_and_new_draws():
    p = study._read(study.PLAN)
    held = {c["id"] for c in p["assessment"]}
    original = study._read(study.START)["cards"]
    future = study._read(study.full.PLAN)["practice"]
    assert not held & {c["id"] for c in original + future}
    assert len(held) == 16 and len(p["assessment"]) == 16
    assert sorted(p["exam_origin"].values()) == ["TT157"]*4 + ["TT180"]*12
    for key in ("seed", "reply_seed"):
        old = set()
        for f in (study.drill.early.PLAN, study.drill.late.PLAN):
            old |= {c[key] for c in study._read(f)["assessment"]}
        for c in p["assessment"]:
            assert c[key] not in old
            old.add(c[key])
