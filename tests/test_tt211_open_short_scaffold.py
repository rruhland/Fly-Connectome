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


def test_live_and_frozen_results_complete_all_assigned_points():
    p=study._read(study.PLAN)
    s=study._read(study.ROOT/"results.json")
    live=study._read(study.LIVE)
    attained=study.id_line(live,p["practice"],p["starting_digest"],False)
    assert attained==s["continued_bank"]["digest"]
    assert s["continued_bank"]["serial"]==548
    assert [s["continued_bank"]["composition"][x] for x in ("old_short_rows","new_earlier_than_last8_rows","new_last8_rows")] == [0,439,329]
    assert [s["training_pair_scores"][x]["own"] for x in ("full_then_open","short_then_open")] == [182,242]
    assert s["paired_live"]["same"]["outcomes"]=={"1_to_1":26,"1_to_0":2,"0_to_0":5,"0_to_1":2}
    for stage,digest in zip(("before","after"),(p["starting_digest"],attained),strict=True):
        study.id_line(study._read(study.output(stage)),p["assessment"],digest,True)
    assert [s["held"][x]["own"] for x in ("before","after")]==[110,158]
    assert [s["held"][x]["thresholds"]["15"] for x in ("before","after")]==[1,3]
    assert s["held"]["effects"]["same"]["outcomes"]=={"1_to_1":18,"0_to_0":1}


def test_same_bank_evidence_has_post_reward_divergence_and_exact_native_proofs():
    s=study._read(study.ROOT/"results.json")["same_bank_probes"]
    assert [(r["before"],r["after"],r["change_tick"],r["prior_paid"]) for r in s["games"].values()] == [
        (6,11,436,4), (12,16,766,7), (2,2,None,2), (7,7,640,6)
    ]
    assert s["delta"]["sum"]==9
    replay=study._read(study.ROOT/"native-verification.json")["proofs"]
    assert len(replay)==10
    for f,sha in replay.items():
        assert study._hash(study.ROOT/f)==sha
        d=study._read(study.ROOT/f)
        assert d["clearance"]["penetration_samples"]==0 and d["launches"]==1
